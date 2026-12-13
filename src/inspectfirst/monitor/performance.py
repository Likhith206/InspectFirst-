"""Data health, delayed-label shadow evaluation, and served-list follow-up checks."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from inspectfirst.config import Settings, SocrataConfig
from inspectfirst.data.clean import normalize_text
from inspectfirst.data.socrata import SchemaMismatchError, SocrataClient
from inspectfirst.features.build import build_features
from inspectfirst.logs import get_logger
from inspectfirst.models.baselines import score_b0
from inspectfirst.models.evaluate import compute_classification_metrics
from inspectfirst.models.predictor import ChampionPredictor

logger = get_logger(__name__)

SERVED_FOLLOWUP_NOTE = (
    "Informational only: served-list follow-up metrics are biased by CDPH's own "
    "inspection scheduling and selection."
)


def _normalize_dates(series: pd.Series) -> pd.Series:
    dt = pd.to_datetime(series, errors="coerce")
    if getattr(dt.dt, "tz", None) is not None:
        dt = dt.dt.tz_localize(None)
    return dt


def compute_data_health(
    history_df: pd.DataFrame,
    as_of_date: str,
    reports_dir: Path,
    *,
    check_schema: bool = False,
    schema_checker: Callable[[], tuple[list[str], bool]] | None = None,
    socrata_cfg: SocrataConfig | None = None,
) -> dict[str, Any]:
    """Compute freshness, 7-day ingestion volume, quarantine rate, and schema status."""
    as_of_ts = pd.Timestamp(as_of_date).normalize()

    if history_df.empty or "inspection_date" not in history_df.columns:
        max_dt: pd.Timestamp | None = None
    else:
        insp_dates = _normalize_dates(history_df["inspection_date"]).dropna()
        max_dt = insp_dates.max().normalize() if not insp_dates.empty else None

    freshness_days = int((as_of_ts - max_dt).days) if max_dt is not None else None
    data_max_date = max_dt.strftime("%Y-%m-%d") if max_dt is not None else None

    rows_first_seen_7d = 0
    if not history_df.empty and "first_seen_at" in history_df.columns:
        fs_raw = pd.to_datetime(history_df["first_seen_at"], errors="coerce", utc=True)
        fs_naive = fs_raw.dt.tz_localize(None)
        cutoff_start = as_of_ts - pd.Timedelta(days=7)
        cutoff_end = as_of_ts + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
        rows_first_seen_7d = int(((fs_naive >= cutoff_start) & (fs_naive <= cutoff_end)).sum())

    quarantine_rate = 0.0
    validation_pull_date: str | None = None
    validation_passed: bool | None = None
    val_path = reports_dir / "validation" / "latest_validation.json"
    if val_path.exists():
        try:
            val_payload = json.loads(val_path.read_text(encoding="utf-8"))
            quarantine_rate = float(val_payload.get("quarantine_rate", 0.0) or 0.0)
            validation_pull_date = val_payload.get("pull_date")
            validation_passed = val_payload.get("passed")
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            logger.warning("Failed to parse validation report %s: %s", val_path, exc)

    schema_status = "skipped"
    schema_changed = False
    schema_error: str | None = None
    if check_schema:
        try:
            if schema_checker is not None:
                schema_checker()
            else:
                SocrataClient(socrata_cfg or SocrataConfig()).assert_schema()
            schema_status = "ok"
        except SchemaMismatchError as exc:
            schema_status = "changed"
            schema_changed = True
            schema_error = str(exc)
            logger.error("Upstream Socrata schema mismatch detected: %s", exc)
        except Exception as exc:  # noqa: BLE001
            schema_status = "error"
            schema_error = str(exc)
            logger.warning("Schema check failed without confirming change: %s", exc)

    return {
        "as_of_date": as_of_ts.strftime("%Y-%m-%d"),
        "data_max_date": data_max_date,
        "freshness_days": freshness_days,
        "total_rows": int(len(history_df)),
        "rows_first_seen_7d": rows_first_seen_7d,
        "quarantine_rate": round(quarantine_rate, 6),
        "validation_pull_date": validation_pull_date,
        "validation_passed": validation_passed,
        "schema_status": schema_status,
        "schema_changed": schema_changed,
        "schema_error": schema_error,
    }


def compute_shadow_evaluation(
    history_df: pd.DataFrame,
    predictor: ChampionPredictor,
    cfg: Settings,
    as_of_date: str,
) -> tuple[dict[str, Any], pd.DataFrame, np.ndarray]:
    """Evaluate champion and B0 on settled routine inspections in the shadow window.

    Returns `(metrics_dict, features_df, champion_scores)`.
    """
    as_of_ts = pd.Timestamp(as_of_date).normalize()
    settle = int(cfg.labels.label_settle_days)
    perf_days = int(cfg.monitoring.performance_window_days)
    win_end = as_of_ts - pd.Timedelta(days=settle)
    win_start = win_end - pd.Timedelta(days=perf_days)

    base_payload: dict[str, Any] = {
        "window_start": win_start.strftime("%Y-%m-%d"),
        "window_end": win_end.strftime("%Y-%m-%d"),
        "n_rows": 0,
        "n_positives": 0,
        "base_fail_rate": None,
        "pr_auc": None,
        "lift_at_10": None,
        "brier_score": None,
        "b0_pr_auc": None,
        "b0_lift_at_10": None,
        "champion_beats_b0": None,
        "mean_score": None,
    }

    if history_df.empty:
        empty_feats = build_features(
            history_df,
            pd.DataFrame(columns=["license_", "as_of_date"]),
            predictor.feature_cfg,
        )
        return base_payload, empty_feats, np.array([], dtype=float)

    work = history_df.copy()
    work["_insp_dt"] = _normalize_dates(work["inspection_date"])
    if "inspection_type_norm" in work.columns:
        work["_type_norm"] = work["inspection_type_norm"].astype("object")
    elif "inspection_type" in work.columns:
        work["_type_norm"] = work["inspection_type"].map(normalize_text)
    else:
        work["_type_norm"] = None

    license_num = pd.to_numeric(work["license_"], errors="coerce")
    valid_outcomes = set(cfg.labels.positive) | set(cfg.labels.negative)
    mask = (
        license_num.notna()
        & (license_num > 0)
        & (work["_type_norm"] == cfg.labels.routine_type)
        & work["results"].isin(valid_outcomes)
        & (work["_insp_dt"] >= win_start)
        & (work["_insp_dt"] <= win_end)
    )
    sort_cols = ["_insp_dt"] + (["inspection_id"] if "inspection_id" in work.columns else [])
    targets = work.loc[mask].sort_values(sort_cols).reset_index(drop=True)

    if targets.empty:
        empty_feats = build_features(
            history_df,
            pd.DataFrame(columns=["license_", "as_of_date"]),
            predictor.feature_cfg,
        )
        return base_payload, empty_feats, np.array([], dtype=float)

    requests = pd.DataFrame(
        {
            "license_": pd.to_numeric(targets["license_"], errors="coerce").astype("int64").values,
            "as_of_date": targets["_insp_dt"].values,
        }
    )
    features_df = build_features(history_df, requests, predictor.feature_cfg)

    y_true = targets["results"].isin(cfg.labels.positive).astype(int).to_numpy()
    tie_breaker = (
        targets["inspection_id"].to_numpy()
        if "inspection_id" in targets.columns
        else np.arange(len(targets))
    )

    champ_scores = predictor.predict_proba(features_df)
    b0_scores = score_b0(features_df)

    champ_m = compute_classification_metrics(
        y_true,
        champ_scores,
        is_probability=True,
        top_fractions=[0.10],
        tie_breaker=tie_breaker,
    )
    b0_m = compute_classification_metrics(
        y_true,
        b0_scores,
        is_probability=False,
        top_fractions=[0.10],
        tie_breaker=tie_breaker,
    )

    has_both_classes = len(np.unique(y_true)) > 1
    champion_beats_b0: bool | None = (
        bool(float(champ_m["pr_auc"]) > float(b0_m["pr_auc"])) if has_both_classes else None
    )

    metrics = {
        "window_start": win_start.strftime("%Y-%m-%d"),
        "window_end": win_end.strftime("%Y-%m-%d"),
        "n_rows": int(champ_m["n_rows"]),
        "n_positives": int(champ_m["n_positives"]),
        "base_fail_rate": float(champ_m["base_fail_rate"]),
        "pr_auc": float(champ_m["pr_auc"]),
        "lift_at_10": float(champ_m["lift_at_10"]),
        "brier_score": (
            float(champ_m["brier_score"]) if champ_m["brier_score"] is not None else None
        ),
        "b0_pr_auc": float(b0_m["pr_auc"]),
        "b0_lift_at_10": float(b0_m["lift_at_10"]),
        "champion_beats_b0": champion_beats_b0,
        "mean_score": round(float(np.mean(champ_scores)), 6) if len(champ_scores) else None,
    }
    return metrics, features_df, champ_scores


def compute_shadow_performance(
    history_df: pd.DataFrame,
    predictor: ChampionPredictor,
    cfg: Settings,
    as_of_date: str,
) -> dict[str, Any]:
    """Compute delayed-label shadow performance for champion vs B0."""
    metrics, _, _ = compute_shadow_evaluation(history_df, predictor, cfg, as_of_date)
    return metrics


def compute_served_followup(
    history_df: pd.DataFrame,
    log_dir: Path,
    as_of_date: str,
    lookback_days: int = 60,
    *,
    positive_results: tuple[str, ...] = ("Fail",),
    negative_results: tuple[str, ...] = ("Pass", "Pass w/ Conditions"),
) -> dict[str, Any]:
    """Measure subsequent inspections and fail rate for licenses served via `/rank`."""
    as_of_ts = pd.Timestamp(as_of_date).normalize()
    win_start = as_of_ts - pd.Timedelta(days=int(lookback_days))

    empty_result: dict[str, Any] = {
        "lookback_days": int(lookback_days),
        "window_start": win_start.strftime("%Y-%m-%d"),
        "window_end": as_of_ts.strftime("%Y-%m-%d"),
        "served_licenses": 0,
        "inspected_count": 0,
        "inspected_share": 0.0,
        "outcome_count": 0,
        "fail_count": 0,
        "fail_rate": None,
        "note": SERVED_FOLLOWUP_NOTE,
    }

    log_path = log_dir / "predictions.jsonl"
    if not log_path.exists():
        return empty_result

    earliest_served: dict[int, pd.Timestamp] = {}
    with log_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if rec.get("endpoint") != "/rank":
                continue

            params = rec.get("params") or {}
            date_str = params.get("date") or str(rec.get("timestamp", ""))[:10]
            served_ts = pd.to_datetime(date_str, errors="coerce")
            if pd.isna(served_ts):
                continue
            served_ts = served_ts.normalize()
            if not (win_start <= served_ts <= as_of_ts):
                continue

            for item in rec.get("predictions") or []:
                lic_raw = item.get("license")
                if lic_raw is None:
                    continue
                try:
                    lic = int(lic_raw)
                except (TypeError, ValueError):
                    continue
                if lic <= 0:
                    continue
                prev = earliest_served.get(lic)
                if prev is None or served_ts < prev:
                    earliest_served[lic] = served_ts

    served_licenses = len(earliest_served)
    if served_licenses == 0 or history_df.empty:
        empty_result["served_licenses"] = served_licenses
        return empty_result

    work = history_df[["license_", "inspection_date", "results"]].copy()
    work["license_"] = pd.to_numeric(work["license_"], errors="coerce")
    work["_insp_dt"] = _normalize_dates(work["inspection_date"])
    work = work.loc[
        work["license_"].isin(list(earliest_served.keys())) & work["_insp_dt"].notna()
    ].copy()
    work["license_"] = work["license_"].astype("int64")
    work = work.sort_values("_insp_dt")

    valid_outcomes = set(positive_results) | set(negative_results)
    inspected_count = 0
    outcome_count = 0
    fail_count = 0

    for lic, served_ts in earliest_served.items():
        later = work.loc[
            (work["license_"] == lic)
            & (work["_insp_dt"] > served_ts)
            & (work["_insp_dt"] <= as_of_ts)
        ]
        if later.empty:
            continue
        inspected_count += 1
        with_outcome = later.loc[later["results"].isin(valid_outcomes)]
        if not with_outcome.empty:
            outcome_count += 1
            if str(with_outcome.iloc[0]["results"]) in set(positive_results):
                fail_count += 1

    return {
        "lookback_days": int(lookback_days),
        "window_start": win_start.strftime("%Y-%m-%d"),
        "window_end": as_of_ts.strftime("%Y-%m-%d"),
        "served_licenses": int(served_licenses),
        "inspected_count": int(inspected_count),
        "inspected_share": round(float(inspected_count / served_licenses), 6),
        "outcome_count": int(outcome_count),
        "fail_count": int(fail_count),
        "fail_rate": round(float(fail_count / outcome_count), 6) if outcome_count > 0 else None,
        "note": SERVED_FOLLOWUP_NOTE,
    }
