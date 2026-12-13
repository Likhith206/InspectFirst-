"""Historical drift replay experiment comparing frozen vs retrain-on-alert vs monthly retrain."""

from __future__ import annotations

import html
import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from inspectfirst.config import Settings
from inspectfirst.features.build import (
    FEATURE_NAMES,
    FeatureConfig,
    build_features,
    fit_feature_config,
    register_history_table,
)
from inspectfirst.logs import get_logger
from inspectfirst.models.baselines import score_b0
from inspectfirst.models.calibration import apply_calibrator, fit_isotonic_calibrator
from inspectfirst.models.evaluate import compute_classification_metrics, prepare_lgbm_features

logger = get_logger(__name__)

MAX_REFERENCE_ROWS = 20_000
LGBM_NUM_THREADS = 4

METRICS_COLUMNS: tuple[str, ...] = (
    "policy",
    "month",
    "volume",
    "base_fail_rate",
    "pr_auc",
    "b0_pr_auc",
    "roc_auc",
    "brier_score",
    "precision_at_10",
    "lift_at_10",
    "b0_lift_at_10",
    "drift_share",
    "score_psi",
    "model_version",
    "retrained",
    "promoted",
)

ALERTS_COLUMNS: tuple[str, ...] = (
    "policy",
    "month",
    "rule",
    "severity",
    "value",
    "threshold",
    "message",
)


@dataclass
class _ReplayModel:
    """In-memory trained booster, calibrator, feature config, and reference sample."""

    version: str
    booster: lgb.Booster
    calibrator: dict[str, Any]
    feature_cfg: FeatureConfig
    ref_features: pd.DataFrame
    ref_scores: np.ndarray
    ref_pr_auc: float
    best_params: tuple[int, float, int]


def _import_evidently() -> tuple[Any, Any]:
    """Import Evidently Report/DataDriftPreset with pandas 3.1+ compatibility shim."""
    import pandas.core.dtypes.common as pd_common

    # evidently==0.7.23 imports infer_dtype_from_object removed in pandas 3.1.
    if not hasattr(pd_common, "infer_dtype_from_object"):
        pd_common.infer_dtype_from_object = (  # type: ignore[attr-defined]
            lambda val: np.dtype(val) if not isinstance(val, type) else val
        )

    from evidently import Report
    from evidently.presets import DataDriftPreset

    return Report, DataDriftPreset


def compute_score_psi(
    reference_scores: np.ndarray,
    current_scores: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Population Stability Index using reference quantile bins."""
    ref = np.asarray(reference_scores, dtype=float)
    cur = np.asarray(current_scores, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    eps = 1e-6
    ref_pct = np.maximum(ref_counts / max(float(ref_counts.sum()), 1.0), eps)
    cur_pct = np.maximum(cur_counts / max(float(cur_counts.sum()), 1.0), eps)
    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(max(0.0, psi), 6)


def compute_evidently_drift_share(
    current_df: pd.DataFrame,
    reference_df: pd.DataFrame,
) -> float:
    """Compute share of drifted input features using Evidently DataDriftPreset."""
    if len(current_df) < 2 or len(reference_df) < 2:
        return 0.0

    report_cls, drift_preset_cls = _import_evidently()
    cols = list(FEATURE_NAMES)
    snap = report_cls([drift_preset_cls()]).run(current_df[cols], reference_df[cols])
    snap_dict = snap.dict()
    for metric in snap_dict.get("metrics", []):
        metric_type = str(metric.get("config", {}).get("type", ""))
        metric_name = str(metric.get("metric_name", ""))
        if "DriftedColumnsCount" in metric_type or metric_name.startswith("DriftedColumnsCount"):
            val = metric.get("value", {})
            if isinstance(val, dict) and "share" in val:
                return round(float(val["share"]), 6)
    return 0.0


def _train_lgbm_with_calibration(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    facility_levels: tuple[str, ...],
    cfg: Settings,
    param_grid: list[tuple[int, float, int]],
) -> tuple[lgb.Booster, dict[str, Any], dict[str, Any], tuple[int, float, int]]:
    """Train LightGBM over `param_grid`, fit isotonic calibrator on valid, return best."""
    y_train = train_df["label"].to_numpy(dtype=int)
    y_valid = valid_df["label"].to_numpy(dtype=int)
    valid_ties = valid_df["inspection_id"].to_numpy()

    x_train = prepare_lgbm_features(train_df, facility_levels)
    x_valid = prepare_lgbm_features(valid_df, facility_levels)

    dtrain = lgb.Dataset(x_train, label=y_train, free_raw_data=False)
    dvalid = lgb.Dataset(x_valid, label=y_valid, reference=dtrain, free_raw_data=False)

    best_booster: lgb.Booster | None = None
    best_cal: dict[str, Any] = {}
    best_metrics: dict[str, Any] = {}
    best_params: tuple[int, float, int] = param_grid[0]
    best_pr_auc = -1.0

    for num_leaves, lr, min_child in param_grid:
        lgb_params = {
            "objective": "binary",
            "metric": "average_precision",
            "boosting_type": "gbdt",
            "num_leaves": int(num_leaves),
            "learning_rate": float(lr),
            "min_child_samples": int(min_child),
            "feature_fraction": 0.9,
            "bagging_fraction": 0.9,
            "bagging_freq": 1,
            "seed": cfg.project.seed,
            "deterministic": True,
            "force_col_wise": True,
            "num_threads": LGBM_NUM_THREADS,
            "verbose": -1,
        }
        booster = lgb.train(
            lgb_params,
            dtrain,
            num_boost_round=cfg.models.max_rounds,
            valid_sets=[dvalid],
            valid_names=["valid"],
            callbacks=[lgb.early_stopping(cfg.models.early_stopping_rounds, verbose=False)],
        )
        raw_valid = booster.predict(x_valid)
        cal = fit_isotonic_calibrator(raw_valid, y_valid)
        cal_valid = apply_calibrator(raw_valid, cal)
        m = compute_classification_metrics(
            y_valid,
            cal_valid,
            is_probability=True,
            top_fractions=[0.10],
            tie_breaker=valid_ties,
        )
        if float(m["pr_auc"]) > best_pr_auc:
            best_pr_auc = float(m["pr_auc"])
            best_booster = booster
            best_cal = cal
            best_metrics = m
            best_params = (int(num_leaves), float(lr), int(min_child))

    assert best_booster is not None
    return best_booster, best_cal, best_metrics, best_params


def _build_replay_model(
    *,
    version: str,
    targets_df: pd.DataFrame,
    train_mask: pd.Series,
    valid_mask: pd.Series,
    history_df: pd.DataFrame,
    con: duckdb.DuckDBPyConnection,
    cfg: Settings,
    param_grid: list[tuple[int, float, int]],
    precomputed_df: pd.DataFrame | None = None,
    precomputed_fcfg: FeatureConfig | None = None,
) -> _ReplayModel:
    """Fit FeatureConfig on train split, build/reuse features, train LightGBM + calibrator."""
    train_targets = targets_df.loc[train_mask].copy()
    valid_targets = targets_df.loc[valid_mask].copy()
    if train_targets.empty or valid_targets.empty:
        raise ValueError(f"Empty train or valid split while training {version}.")

    if precomputed_df is not None and precomputed_fcfg is not None:
        fcfg = precomputed_fcfg
        train_df = precomputed_df.loc[train_mask].reset_index(drop=True)
        valid_df = precomputed_df.loc[valid_mask].reset_index(drop=True)
    else:
        fcfg = fit_feature_config(train_targets, cfg)
        sub_targets = targets_df.loc[train_mask | valid_mask].copy()
        requests = pd.DataFrame(
            {
                "license_": sub_targets["license_"].astype("int64").values,
                "as_of_date": sub_targets["inspection_date"].values,
            }
        )
        feat_df = build_features(history_df, requests, fcfg, con=con)
        combined = pd.concat(
            [
                sub_targets[["inspection_id", "license_", "inspection_date", "label"]].reset_index(
                    drop=True
                ),
                feat_df.reset_index(drop=True),
            ],
            axis=1,
        )
        is_train = train_mask.loc[train_mask | valid_mask].to_numpy()
        train_df = combined.loc[is_train & (combined["prior_inspections"] > 0)].reset_index(
            drop=True
        )
        valid_df = combined.loc[(~is_train) & (combined["prior_inspections"] > 0)].reset_index(
            drop=True
        )

    if len(train_df) < 10 or len(valid_df) < 5:
        raise ValueError(
            f"Insufficient rows for {version}: train={len(train_df)}, valid={len(valid_df)}"
        )
    if train_df["label"].nunique() < 2 or valid_df["label"].nunique() < 2:
        raise ValueError(f"Single-class split encountered while training {version}.")

    booster, calibrator, valid_metrics, best_params = _train_lgbm_with_calibration(
        train_df, valid_df, fcfg.facility_levels, cfg, param_grid
    )

    ref_src = train_df
    if len(ref_src) > MAX_REFERENCE_ROWS:
        ref_src = ref_src.sample(n=MAX_REFERENCE_ROWS, random_state=cfg.project.seed).reset_index(
            drop=True
        )
    ref_x = prepare_lgbm_features(ref_src, fcfg.facility_levels)
    ref_scores = apply_calibrator(booster.predict(ref_x), calibrator)

    return _ReplayModel(
        version=version,
        booster=booster,
        calibrator=calibrator,
        feature_cfg=fcfg,
        ref_features=ref_x,
        ref_scores=ref_scores,
        ref_pr_auc=float(valid_metrics["pr_auc"]),
        best_params=best_params,
    )


def _score_month(
    model: _ReplayModel,
    month_targets: pd.DataFrame,
    history_df: pd.DataFrame,
    con: duckdb.DuckDBPyConnection,
    *,
    precomputed_month_df: pd.DataFrame | None = None,
    drift_cache: dict[tuple[str, str], float] | None = None,
    month_str: str = "",
    compute_drift: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray]:
    """Score one month with `model` and B0, returning model metrics, B0 metrics, and probs."""
    if precomputed_month_df is not None:
        eval_df = precomputed_month_df
    else:
        requests = pd.DataFrame(
            {
                "license_": month_targets["license_"].astype("int64").values,
                "as_of_date": month_targets["inspection_date"].values,
            }
        )
        feat_df = build_features(history_df, requests, model.feature_cfg, con=con)
        eval_df = pd.concat(
            [
                month_targets[
                    ["inspection_id", "license_", "inspection_date", "label"]
                ].reset_index(drop=True),
                feat_df.reset_index(drop=True),
            ],
            axis=1,
        )
        eval_df = eval_df.loc[eval_df["prior_inspections"] > 0].reset_index(drop=True)

    y_true = eval_df["label"].to_numpy(dtype=int)
    ties = eval_df["inspection_id"].to_numpy()
    x_eval = prepare_lgbm_features(eval_df, model.feature_cfg.facility_levels)
    probs = apply_calibrator(model.booster.predict(x_eval), model.calibrator)

    m_model = compute_classification_metrics(
        y_true, probs, is_probability=True, top_fractions=[0.10], tie_breaker=ties
    )
    m_b0 = compute_classification_metrics(
        y_true, score_b0(eval_df), is_probability=False, top_fractions=[0.10], tie_breaker=ties
    )

    if not compute_drift:
        drift_share = 0.0
    else:
        cache_key = (model.version, month_str)
        if drift_cache is not None and cache_key in drift_cache:
            drift_share = drift_cache[cache_key]
        else:
            drift_share = compute_evidently_drift_share(x_eval, model.ref_features)
            if drift_cache is not None:
                drift_cache[cache_key] = drift_share

    score_psi = compute_score_psi(model.ref_scores, probs)
    m_model["drift_share"] = drift_share
    m_model["score_psi"] = score_psi
    return m_model, m_b0, probs


def _evaluate_month_alerts(
    *,
    policy: str,
    month: str,
    m_model: dict[str, Any],
    m_b0: dict[str, Any],
    ref_pr_auc: float,
    consecutive_b0_losses: int,
    cfg: Settings,
) -> tuple[list[dict[str, Any]], int]:
    """Evaluate Section 13 alert rules for a single scored month."""
    alerts_cfg = cfg.monitoring.alerts
    alerts: list[dict[str, Any]] = []

    pr_auc = float(m_model["pr_auc"])
    b0_pr_auc = float(m_b0["pr_auc"])
    lift_10 = float(m_model["lift_at_10"])
    drift_share = float(m_model["drift_share"])
    score_psi = float(m_model["score_psi"])

    # 1. Critical: PR-AUC ratio below threshold
    if ref_pr_auc > 0:
        pr_ratio = pr_auc / ref_pr_auc
        if pr_ratio < alerts_cfg.pr_auc_ratio_critical:
            alerts.append(
                {
                    "policy": policy,
                    "month": month,
                    "rule": "pr_auc_ratio_critical",
                    "severity": "critical",
                    "value": round(pr_ratio, 6),
                    "threshold": alerts_cfg.pr_auc_ratio_critical,
                    "message": (
                        f"PR-AUC {pr_auc:.4f} dropped to {pr_ratio:.2%} of reference "
                        f"{ref_pr_auc:.4f} (< {alerts_cfg.pr_auc_ratio_critical:.2f})."
                    ),
                }
            )

    # 2. Critical: two consecutive months failing to beat B0 PR-AUC
    new_losses = consecutive_b0_losses + 1 if pr_auc <= b0_pr_auc else 0

    if new_losses >= 2:
        alerts.append(
            {
                "policy": policy,
                "month": month,
                "rule": "two_consecutive_b0_losses",
                "severity": "critical",
                "value": float(new_losses),
                "threshold": 2.0,
                "message": (
                    f"Model PR-AUC ({pr_auc:.4f}) failed to beat B0 ({b0_pr_auc:.4f}) "
                    f"for {new_losses} consecutive months."
                ),
            }
        )

    # 3. Warning: drifted feature share
    if drift_share > alerts_cfg.drift_share_warning:
        alerts.append(
            {
                "policy": policy,
                "month": month,
                "rule": "drift_share_warning",
                "severity": "warning",
                "value": round(drift_share, 6),
                "threshold": alerts_cfg.drift_share_warning,
                "message": (
                    f"Drifted feature share {drift_share:.3f} exceeds "
                    f"{alerts_cfg.drift_share_warning:.3f}."
                ),
            }
        )

    # 4. Warning: score PSI
    if score_psi > alerts_cfg.score_psi_warning:
        alerts.append(
            {
                "policy": policy,
                "month": month,
                "rule": "score_psi_warning",
                "severity": "warning",
                "value": round(score_psi, 6),
                "threshold": alerts_cfg.score_psi_warning,
                "message": (
                    f"Score PSI {score_psi:.3f} exceeds {alerts_cfg.score_psi_warning:.3f}."
                ),
            }
        )

    # 5. Warning: top-10% lift below floor
    if lift_10 < alerts_cfg.lift_top10_warning:
        alerts.append(
            {
                "policy": policy,
                "month": month,
                "rule": "lift_top10_warning",
                "severity": "warning",
                "value": round(lift_10, 6),
                "threshold": alerts_cfg.lift_top10_warning,
                "message": (
                    f"Top-10% lift {lift_10:.3f} fell below {alerts_cfg.lift_top10_warning:.3f}."
                ),
            }
        )

    return alerts, new_losses


def _passes_promotion_gate(
    chal_metrics: dict[str, Any],
    active_metrics: dict[str, Any],
    b0_metrics: dict[str, Any],
    cfg: Settings,
) -> bool:
    """Apply Section 10 promotion gate comparing challenger vs active model and B0."""
    promo = cfg.promotion
    b0_gain = float(chal_metrics["pr_auc"]) - float(b0_metrics["pr_auc"])
    beats_b0 = b0_gain >= promo.min_gain_over_b0_pr_auc
    pr_ok = (
        float(chal_metrics["pr_auc"]) >= float(active_metrics["pr_auc"]) - promo.pr_auc_tolerance
    )
    brier_ok = (
        float(chal_metrics["brier_score"])
        <= float(active_metrics["brier_score"]) + promo.brier_tolerance
    )
    lift_ok = (
        float(chal_metrics["lift_at_10"])
        >= float(active_metrics["lift_at_10"]) - promo.lift_tolerance
    )
    return bool(beats_b0 and pr_ok and brier_ok and lift_ok)


def _lookback_masks(
    targets_df: pd.DataFrame,
    end_period: pd.Period,
    lookback_months: int,
) -> tuple[pd.Series, pd.Series]:
    """Compute boolean masks for `[end - lookback + 1, end - 3]` train and last-3m valid."""
    val_months = 3 if lookback_months > 3 else 1
    lb_start_p = end_period - (lookback_months - 1)
    val_start_p = end_period - (val_months - 1)

    lb_start_ts = lb_start_p.to_timestamp(how="start").normalize()
    val_start_ts = val_start_p.to_timestamp(how="start").normalize()
    lb_end_ts = end_period.to_timestamp(how="end").normalize()

    dates = targets_df["inspection_date"]
    train_mask = (dates >= lb_start_ts) & (dates < val_start_ts)
    valid_mask = (dates >= val_start_ts) & (dates <= lb_end_ts)
    return train_mask, valid_mask


def _metrics_row(
    *,
    policy: str,
    month: str,
    m_model: dict[str, Any],
    m_b0: dict[str, Any],
    model_version: str,
    retrained: bool,
    promoted: bool,
) -> dict[str, Any]:
    """Build a single row dict matching `METRICS_COLUMNS`."""
    return {
        "policy": policy,
        "month": month,
        "volume": int(m_model["n_rows"]),
        "base_fail_rate": float(m_model["base_fail_rate"]),
        "pr_auc": float(m_model["pr_auc"]),
        "b0_pr_auc": float(m_b0["pr_auc"]),
        "roc_auc": m_model["roc_auc"],
        "brier_score": m_model["brier_score"],
        "precision_at_10": float(m_model["precision_at_10"]),
        "lift_at_10": float(m_model["lift_at_10"]),
        "b0_lift_at_10": float(m_b0["lift_at_10"]),
        "drift_share": float(m_model["drift_share"]),
        "score_psi": float(m_model["score_psi"]),
        "model_version": model_version,
        "retrained": bool(retrained),
        "promoted": bool(promoted),
    }


def _plot_replay_charts(
    metrics_df: pd.DataFrame,
    alerts_df: pd.DataFrame,
    output_dir: Path,
    cfg: Settings,
) -> dict[str, Path]:
    """Generate the 3 matplotlib PNG charts for the replay report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    work = metrics_df.copy()
    work["month_dt"] = pd.to_datetime(work["month"] + "-01")

    policy_styles = {
        "A_frozen": ("Policy A (Frozen R0)", "#1f77b4", "-"),
        "B_retrain_on_alert": ("Policy B (Retrain on Alert)", "#d62728", "-"),
        "C_monthly_retrain": ("Policy C (Monthly Retrain)", "#2ca02c", "--"),
    }

    min_dt = work["month_dt"].min()
    max_dt = work["month_dt"].max()
    markers = [
        (pd.Timestamp("2018-07-01"), "2018-07 Food Code", "#6a3d9a"),
        (pd.Timestamp("2020-03-01"), "2020-03 COVID-19", "#ff7f00"),
    ]

    b_alerts = (
        work.loc[(work["policy"] == "B_retrain_on_alert") & (work["retrained"])]
        if "B_retrain_on_alert" in set(work["policy"])
        else work.iloc[0:0]
    )
    b_promos = (
        work.loc[(work["policy"] == "B_retrain_on_alert") & (work["promoted"])]
        if "B_retrain_on_alert" in set(work["policy"])
        else work.iloc[0:0]
    )

    def _add_regime_markers(ax: plt.Axes, *, show_labels: bool = False) -> None:
        for dt, label, color in markers:
            if min_dt <= dt <= max_dt:
                ax.axvline(
                    dt,
                    color=color,
                    linestyle=":",
                    linewidth=1.4,
                    label=label if show_labels else None,
                )

    # 1. PR-AUC and Lift@10%
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    b0_series = work.drop_duplicates(subset=["month"]).sort_values("month_dt")
    ax1.plot(
        b0_series["month_dt"],
        b0_series["b0_pr_auc"],
        color="#7f7f7f",
        linestyle=":",
        linewidth=1.4,
        label="B0 (status-quo proxy)",
    )
    ax2.plot(
        b0_series["month_dt"],
        b0_series["b0_lift_at_10"],
        color="#7f7f7f",
        linestyle=":",
        linewidth=1.4,
        label="B0 (status-quo proxy)",
    )

    for pol, grp in work.groupby("policy", sort=False):
        g = grp.sort_values("month_dt")
        label, color, ls = policy_styles.get(str(pol), (str(pol), None, "-"))
        ax1.plot(g["month_dt"], g["pr_auc"], label=label, color=color, linestyle=ls, linewidth=1.7)
        ax2.plot(
            g["month_dt"], g["lift_at_10"], label=label, color=color, linestyle=ls, linewidth=1.7
        )

    if not b_promos.empty:
        ax1.scatter(
            b_promos["month_dt"],
            b_promos["pr_auc"],
            color="#d62728",
            marker="^",
            s=45,
            zorder=5,
            label="Policy B promoted",
        )
        ax2.scatter(
            b_promos["month_dt"],
            b_promos["lift_at_10"],
            color="#d62728",
            marker="^",
            s=45,
            zorder=5,
            label="Policy B promoted",
        )
    if not b_alerts.empty:
        for i, dt in enumerate(b_alerts["month_dt"]):
            ax1.axvline(
                dt,
                color="#d62728",
                alpha=0.14,
                linewidth=0.9,
                label="Policy B alert/retrain" if i == 0 else None,
            )
            ax2.axvline(dt, color="#d62728", alpha=0.14, linewidth=0.9)

    _add_regime_markers(ax1, show_labels=True)
    _add_regime_markers(ax2, show_labels=False)
    ax1.set_title("Monthly Replay Performance: PR-AUC and Top-10% Lift")
    ax1.set_ylabel("PR-AUC")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="best", fontsize=8, ncol=2)

    ax2.axhline(
        cfg.monitoring.alerts.lift_top10_warning,
        color="#e377c2",
        linestyle="--",
        linewidth=1.0,
        label="Lift warning floor",
    )
    ax2.set_ylabel("Lift @ Top 10%")
    ax2.set_xlabel("Month")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="best", fontsize=8, ncol=2)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    fig.tight_layout()
    pr_lift_path = output_dir / "replay_pr_auc_lift.png"
    fig.savefig(pr_lift_path, dpi=150)
    plt.close(fig)

    # 2. Drift share & Score PSI
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True)
    for pol, grp in work.groupby("policy", sort=False):
        g = grp.sort_values("month_dt")
        label, color, ls = policy_styles.get(str(pol), (str(pol), None, "-"))
        ax1.plot(
            g["month_dt"], g["drift_share"], label=label, color=color, linestyle=ls, linewidth=1.7
        )
        ax2.plot(
            g["month_dt"], g["score_psi"], label=label, color=color, linestyle=ls, linewidth=1.7
        )

    if not b_alerts.empty:
        for i, dt in enumerate(b_alerts["month_dt"]):
            ax1.axvline(
                dt,
                color="#d62728",
                alpha=0.14,
                linewidth=0.9,
                label="Policy B alert/retrain" if i == 0 else None,
            )
            ax2.axvline(dt, color="#d62728", alpha=0.14, linewidth=0.9)

    _add_regime_markers(ax1, show_labels=True)
    _add_regime_markers(ax2, show_labels=False)
    ax1.axhline(
        cfg.monitoring.alerts.drift_share_warning,
        color="#333333",
        linestyle="--",
        linewidth=1.1,
        label="Drift share warning",
    )
    ax2.axhline(
        cfg.monitoring.alerts.score_psi_warning,
        color="#333333",
        linestyle="--",
        linewidth=1.1,
        label="Score PSI warning",
    )
    ax1.set_title("Monthly Feature Drift Share (Evidently) and Score PSI")
    ax1.set_ylabel("Drifted Feature Share")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="best", fontsize=8, ncol=2)
    ax2.set_ylabel("Score PSI (10 bins)")
    ax2.set_xlabel("Month")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="best", fontsize=8, ncol=2)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    fig.tight_layout()
    drift_path = output_dir / "replay_drift_psi.png"
    fig.savefig(drift_path, dpi=150)
    plt.close(fig)

    # 3. Monthly routine volume and fail rate
    vol_series = work.drop_duplicates(subset=["month"]).sort_values("month_dt")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    ax1.bar(vol_series["month_dt"], vol_series["volume"], width=22, color="#4c78a8", alpha=0.85)
    ax2.plot(
        vol_series["month_dt"],
        vol_series["base_fail_rate"] * 100.0,
        color="#e45756",
        marker="o",
        markersize=3.5,
        linewidth=1.6,
    )
    _add_regime_markers(ax1, show_labels=True)
    _add_regime_markers(ax2, show_labels=False)
    ax1.set_title("Monthly Routine Inspection Volume and Base Fail Rate")
    ax1.set_ylabel("Routine Inspections (n)")
    ax1.grid(alpha=0.25)
    _, legend_labels = ax1.get_legend_handles_labels()
    if legend_labels:
        ax1.legend(loc="best", fontsize=8)
    ax2.set_ylabel("Base Fail Rate (%)")
    ax2.set_xlabel("Month")
    ax2.grid(alpha=0.25)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    fig.tight_layout()
    vol_path = output_dir / "replay_volume_fail_rate.png"
    fig.savefig(vol_path, dpi=150)
    plt.close(fig)

    _ = alerts_df
    return {
        "pr_auc_lift": pr_lift_path,
        "drift_psi": drift_path,
        "volume_fail_rate": vol_path,
    }


def generate_replay_summary(
    metrics_csv: Path,
    alerts_csv: Path,
    summary_md: Path,
) -> Path:
    """Generate `replay_summary.md` purely from `replay_metrics.csv` and `replay_alerts.csv`."""
    metrics_df = pd.read_csv(metrics_csv)
    alerts_df = (
        pd.read_csv(alerts_csv)
        if alerts_csv.exists()
        else pd.DataFrame(columns=list(ALERTS_COLUMNS))
    )

    if metrics_df.empty:
        summary_md.write_text(
            "# Drift Replay Summary\n\nNo replay metrics recorded.\n", encoding="utf-8"
        )
        return summary_md

    months = sorted(metrics_df["month"].astype(str).unique().tolist())
    n_months = len(months)
    first_month, last_month = months[0], months[-1]

    table_header = (
        "| Policy | Months | Mean PR-AUC | Mean B0 PR-AUC | Gain vs B0 | Mean Lift@10% | "
        "Mean Brier | Mean Drift Share | Mean Score PSI | Retrains | Promotions | Alerts |"
    )
    table_sep = (
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    lines: list[str] = [
        "# InspectFirst Drift Replay Summary",
        "",
        f"Evaluated **{n_months}** monthly windows from **{first_month}** to **{last_month}**.",
        "",
        "## Policy Comparison",
        "",
        table_header,
        table_sep,
    ]

    policy_stats: dict[str, dict[str, Any]] = {}
    for policy, grp in metrics_df.groupby("policy", sort=False):
        pol = str(policy)
        pol_alerts = alerts_df.loc[alerts_df["policy"] == pol] if not alerts_df.empty else alerts_df
        mean_pr = float(grp["pr_auc"].mean())
        mean_b0 = float(grp["b0_pr_auc"].mean())
        gain = mean_pr - mean_b0
        mean_lift = float(grp["lift_at_10"].mean())
        mean_brier = (
            float(grp["brier_score"].dropna().mean()) if grp["brier_score"].notna().any() else 0.0
        )
        mean_drift = float(grp["drift_share"].mean())
        mean_psi = float(grp["score_psi"].mean())
        retrains = int(grp["retrained"].astype(bool).sum())
        promos = int(grp["promoted"].astype(bool).sum())
        n_alerts = int(len(pol_alerts))
        policy_stats[pol] = {
            "mean_pr": mean_pr,
            "mean_b0": mean_b0,
            "gain": gain,
            "mean_lift": mean_lift,
            "mean_brier": mean_brier,
            "mean_drift": mean_drift,
            "mean_psi": mean_psi,
            "retrains": retrains,
            "promos": promos,
            "alerts": n_alerts,
        }
        lines.append(
            f"| `{pol}` | {len(grp)} | {mean_pr:.4f} | {mean_b0:.4f} | {gain:+.4f} | "
            f"{mean_lift:.2f}x | {mean_brier:.4f} | {mean_drift:.3f} | {mean_psi:.4f} | "
            f"{retrains} | {promos} | {n_alerts} |"
        )

    lines.extend(["", "## Regime Shifts (2018-07 Food Code & 2020-03 COVID-19)", ""])

    pre_2018 = metrics_df.loc[metrics_df["month"] < "2018-07"]
    post_2018_pre_2020 = metrics_df.loc[
        (metrics_df["month"] >= "2018-07") & (metrics_df["month"] < "2020-03")
    ]
    post_2020 = metrics_df.loc[metrics_df["month"] >= "2020-03"]

    def _regime_line(label: str, sub: pd.DataFrame) -> str:
        if sub.empty:
            return f"- **{label}:** no months in window."
        first_pol = str(sub["policy"].iloc[0])
        vol_sub = sub.loc[sub["policy"] == first_pol]
        parts = [
            f"mean monthly volume **{vol_sub['volume'].mean():.1f}**",
            f"mean fail rate **{vol_sub['base_fail_rate'].mean():.2%}**",
        ]
        for pol, pgrp in sub.groupby("policy", sort=False):
            parts.append(
                f"`{pol}` PR-AUC **{pgrp['pr_auc'].mean():.4f}** "
                f"(B0 **{pgrp['b0_pr_auc'].mean():.4f}**, "
                f"Lift@10% **{pgrp['lift_at_10'].mean():.2f}x**, "
                f"Drift **{pgrp['drift_share'].mean():.3f}**, "
                f"PSI **{pgrp['score_psi'].mean():.4f}**)"
            )
        return f"- **{label}:** " + "; ".join(parts) + "."

    lines.append(_regime_line("Pre-2018-07 (< 2018-07)", pre_2018))
    lines.append(_regime_line("Post-2018-07 / Pre-COVID (2018-07 to 2020-02)", post_2018_pre_2020))
    lines.append(_regime_line("COVID & Post-2020-03 (>= 2020-03)", post_2020))

    # Honest automated assessment of July 2018 shift on the frozen baseline
    ref_pol = "A_frozen" if "A_frozen" in policy_stats else str(metrics_df["policy"].iloc[0])
    pre18_ref = pre_2018.loc[pre_2018["policy"] == ref_pol]
    post18_ref = post_2018_pre_2020.loc[post_2018_pre_2020["policy"] == ref_pol]
    if not pre18_ref.empty and not post18_ref.empty:
        d_pr = float(post18_ref["pr_auc"].mean() - pre18_ref["pr_auc"].mean())
        d_psi = float(post18_ref["score_psi"].mean() - pre18_ref["score_psi"].mean())
        d_fail = float(post18_ref["base_fail_rate"].mean() - pre18_ref["base_fail_rate"].mean())
        if abs(d_pr) < 0.015 and abs(d_psi) < 0.05:
            lines.extend(
                [
                    "",
                    f"> **Honest July 2018 Assessment:** Comparing `{ref_pol}` before `2018-07` "
                    f"vs `2018-07..2020-02`, PR-AUC changed by **{d_pr:+.4f}** and score PSI "
                    f"changed by **{d_psi:+.4f}** (base fail rate delta **{d_fail:+.2%}**). "
                    "The July 2018 FDA Food Code transition produced little or no abrupt "
                    "detectable degradation in frozen-model ranking PR-AUC or score PSI.",
                ]
            )
        else:
            lines.extend(
                [
                    "",
                    f"> **July 2018 Shift Observation:** Comparing `{ref_pol}` before `2018-07` vs "
                    f"`2018-07..2020-02`, PR-AUC changed by **{d_pr:+.4f}**, score PSI changed by "
                    f"**{d_psi:+.4f}**, and base fail rate changed by **{d_fail:+.2%}**.",
                ]
            )

    lines.extend(["", "## Alert Counts by Policy and Rule", ""])
    if alerts_df.empty:
        lines.append("No alerts fired during the replay window.")
    else:
        lines.extend(["| Policy | Rule | Severity | Count |", "| --- | --- | --- | ---: |"])
        grouped_alerts = (
            alerts_df.groupby(["policy", "rule", "severity"], sort=True)
            .size()
            .reset_index(name="count")
        )
        for _, arow in grouped_alerts.iterrows():
            lines.append(
                f"| `{arow['policy']}` | `{arow['rule']}` | {arow['severity']} "
                f"| {int(arow['count'])} |"
            )

    lines.append("")
    summary_md.write_text("\n".join(lines), encoding="utf-8")
    return summary_md


def _write_replay_html(
    metrics_df: pd.DataFrame,
    alerts_df: pd.DataFrame,
    out_html: Path,
) -> Path:
    """Write standalone HTML report embedding CSV-derived tables and replay PNG charts."""
    summary_rows: list[str] = []
    for policy, grp in metrics_df.groupby("policy", sort=False):
        pol = str(policy)
        n_alerts = int((alerts_df["policy"] == pol).sum()) if not alerts_df.empty else 0
        summary_rows.append(
            "<tr>"
            f"<td><code>{html.escape(pol)}</code></td>"
            f"<td>{len(grp)}</td>"
            f"<td>{grp['pr_auc'].mean():.4f}</td>"
            f"<td>{grp['b0_pr_auc'].mean():.4f}</td>"
            f"<td>{(grp['pr_auc'] - grp['b0_pr_auc']).mean():+.4f}</td>"
            f"<td>{grp['lift_at_10'].mean():.2f}x</td>"
            f"<td>{grp['drift_share'].mean():.3f}</td>"
            f"<td>{grp['score_psi'].mean():.4f}</td>"
            f"<td>{int(grp['retrained'].astype(bool).sum())}</td>"
            f"<td>{int(grp['promoted'].astype(bool).sum())}</td>"
            f"<td>{n_alerts}</td>"
            "</tr>"
        )

    alert_rows: list[str] = []
    if not alerts_df.empty:
        grouped = (
            alerts_df.groupby(["policy", "rule", "severity"], sort=True)
            .size()
            .reset_index(name="count")
        )
        for _, r in grouped.iterrows():
            alert_rows.append(
                "<tr>"
                f"<td><code>{html.escape(str(r['policy']))}</code></td>"
                f"<td><code>{html.escape(str(r['rule']))}</code></td>"
                f"<td>{html.escape(str(r['severity']))}</td>"
                f"<td>{int(r['count'])}</td>"
                "</tr>"
            )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>InspectFirst Drift Replay Report</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      margin: 2rem auto; max-width: 1120px; color: #1f2937; line-height: 1.5;
    }}
    h1, h2 {{ color: #111827; }}
    table {{ border-collapse: collapse; width: 100%; margin: 1rem 0 2rem 0; font-size: 0.92rem; }}
    th, td {{ border: 1px solid #d1d5db; padding: 0.5rem 0.7rem; text-align: left; }}
    th {{ background: #f3f4f6; }}
    img {{ max-width: 100%; height: auto; border: 1px solid #e5e7eb; margin: 0.75rem 0 1.75rem 0; }}
    code {{ background: #f3f4f6; padding: 0.1rem 0.3rem; border-radius: 3px; }}
  </style>
</head>
<body>
  <h1>InspectFirst Drift Replay Report</h1>
  <p>
    Historical replay comparing frozen R0, alert-triggered retraining with promotion gating,
    and monthly retraining.
  </p>

  <h2>Policy Summary</h2>
  <table>
    <thead>
      <tr>
        <th>Policy</th><th>Months</th><th>Mean PR-AUC</th><th>Mean B0 PR-AUC</th>
        <th>Gain vs B0</th><th>Mean Lift@10%</th><th>Mean Drift Share</th>
        <th>Mean Score PSI</th><th>Retrains</th><th>Promotions</th><th>Alerts</th>
      </tr>
    </thead>
    <tbody>
      {"".join(summary_rows)}
    </tbody>
  </table>

  <h2>Performance Trajectory (PR-AUC &amp; Top-10% Lift)</h2>
  <img src="replay_pr_auc_lift.png" alt="Monthly PR-AUC and Lift@10% per policy" />

  <h2>Feature Drift &amp; Score PSI</h2>
  <img src="replay_drift_psi.png" alt="Monthly Evidently drift share and score PSI" />

  <h2>Routine Inspection Volume &amp; Base Fail Rate</h2>
  <img src="replay_volume_fail_rate.png" alt="Monthly routine volume and base fail rate" />

  <h2>Alerts Fired</h2>
  <table>
    <thead>
      <tr><th>Policy</th><th>Rule</th><th>Severity</th><th>Count</th></tr>
    </thead>
    <tbody>
      {"".join(alert_rows) if alert_rows else '<tr><td colspan="4">No alerts fired.</td></tr>'}
    </tbody>
  </table>
</body>
</html>
"""
    out_html.write_text(html_doc, encoding="utf-8")
    return out_html


def run_replay(
    cfg: Settings,
    processed_path: Path | None = None,
    output_dir: Path | None = None,
    policies: tuple[str, ...] = ("A_frozen", "B_retrain_on_alert", "C_monthly_retrain"),
) -> dict[str, Any]:
    """Run the historical drift replay experiment and write CSV, PNG, HTML, and MD outputs."""
    src_path = processed_path or (cfg.paths.data_dir / "processed" / "inspections.parquet")
    if not src_path.exists():
        raise FileNotFoundError(f"Processed inspections not found at {src_path}")

    out_dir = output_dir or (cfg.paths.reports_dir / "replay")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(src_path)
    df["inspection_date"] = pd.to_datetime(df["inspection_date"])
    if getattr(df["inspection_date"].dt, "tz", None) is not None:
        df["inspection_date"] = df["inspection_date"].dt.tz_localize(None)

    train_start_ts = pd.Timestamp(cfg.replay.train_start).normalize()
    train_end_ts = pd.Timestamp(cfg.replay.train_end).normalize()
    valid_end_ts = pd.Timestamp(cfg.replay.valid_end).normalize()
    score_start_p = pd.Period(cfg.replay.score_start, freq="M")
    score_end_p = pd.Period(cfg.replay.score_end, freq="M")
    score_end_ts = score_end_p.to_timestamp(how="end").normalize()
    lookback_months = int(cfg.replay.retrain_lookback_months)

    valid_outcomes = set(cfg.labels.positive) | set(cfg.labels.negative)
    target_mask = (
        df["license_"].notna()
        & (df["license_"] > 0)
        & (df["inspection_type_norm"] == cfg.labels.routine_type)
        & (df["results"].isin(valid_outcomes))
        & (df["inspection_date"] >= train_start_ts)
        & (df["inspection_date"] <= score_end_ts)
    )
    targets = df.loc[target_mask].sort_values(["inspection_date", "inspection_id"]).copy()
    targets["label"] = targets["results"].isin(cfg.labels.positive).astype("int64")
    targets["year_month"] = targets["inspection_date"].dt.to_period("M").astype(str)
    targets = targets.reset_index(drop=True)

    r0_train_mask = (targets["inspection_date"] >= train_start_ts) & (
        targets["inspection_date"] <= train_end_ts
    )
    r0_valid_mask = (targets["inspection_date"] > train_end_ts) & (
        targets["inspection_date"] <= valid_end_ts
    )
    r0_fcfg = fit_feature_config(targets.loc[r0_train_mask], cfg)

    con = duckdb.connect(database=":memory:")
    try:
        register_history_table(con, df)

        # Build point-in-time features ONCE for all candidate rows under R0's FeatureConfig
        all_requests = pd.DataFrame(
            {
                "license_": targets["license_"].astype("int64").values,
                "as_of_date": targets["inspection_date"].values,
            }
        )
        r0_feats_all = build_features(df, all_requests, r0_fcfg, con=con)
        cols = ["inspection_id", "license_", "inspection_date", "label"]
        r0_full = pd.concat(
            [
                targets[cols].reset_index(drop=True),
                r0_feats_all.reset_index(drop=True),
            ],
            axis=1,
        )
        has_history = r0_full["prior_inspections"] > 0
        targets = targets.loc[has_history].reset_index(drop=True)
        r0_full = r0_full.loc[has_history].reset_index(drop=True)

        r0_train_mask = (r0_full["inspection_date"] >= train_start_ts) & (
            r0_full["inspection_date"] <= train_end_ts
        )
        r0_valid_mask = (r0_full["inspection_date"] > train_end_ts) & (
            r0_full["inspection_date"] <= valid_end_ts
        )

        full_grid = list(
            itertools.product(
                cfg.models.lgbm_grid.num_leaves,
                cfg.models.lgbm_grid.learning_rate,
                cfg.models.lgbm_grid.min_child_samples,
            )
        )
        r0_model = _build_replay_model(
            version="R0",
            targets_df=targets,
            train_mask=r0_train_mask,
            valid_mask=r0_valid_mask,
            history_df=df,
            con=con,
            cfg=cfg,
            param_grid=full_grid,
            precomputed_df=r0_full,
            precomputed_fcfg=r0_fcfg,
        )
        fast_grid = [r0_model.best_params]

        score_periods = list(pd.period_range(score_start_p, score_end_p, freq="M"))
        drift_cache: dict[tuple[str, str], float] = {}
        metrics_rows: list[dict[str, Any]] = []
        alert_rows: list[dict[str, Any]] = []

        for policy in policies:
            active_model = r0_model
            consecutive_b0_losses = 0
            b_version_idx = 0

            for period in score_periods:
                month_str = str(period)
                m_mask = targets["year_month"] == month_str
                month_targets = targets.loc[m_mask]
                if month_targets.empty:
                    continue

                retrained = False
                promoted = False

                if policy == "C_monthly_retrain":
                    lb_train_m, lb_valid_m = _lookback_masks(targets, period - 1, lookback_months)
                    try:
                        c_model = _build_replay_model(
                            version=f"C_{month_str}",
                            targets_df=targets,
                            train_mask=lb_train_m,
                            valid_mask=lb_valid_m,
                            history_df=df,
                            con=con,
                            cfg=cfg,
                            param_grid=fast_grid,
                        )
                        active_model = c_model
                        retrained = True
                        promoted = True
                    except ValueError as exc:
                        logger.warning("Skipping Policy C retrain for %s: %s", month_str, exc)

                precomp_month = r0_full.loc[m_mask] if active_model.version == "R0" else None
                m_model, m_b0, _ = _score_month(
                    active_model,
                    month_targets,
                    df,
                    con,
                    precomputed_month_df=precomp_month,
                    drift_cache=drift_cache,
                    month_str=month_str,
                )

                month_alerts, consecutive_b0_losses = _evaluate_month_alerts(
                    policy=policy,
                    month=month_str,
                    m_model=m_model,
                    m_b0=m_b0,
                    ref_pr_auc=active_model.ref_pr_auc,
                    consecutive_b0_losses=consecutive_b0_losses,
                    cfg=cfg,
                )
                alert_rows.extend(month_alerts)

                if policy == "B_retrain_on_alert" and month_alerts:
                    lb_train_m, lb_valid_m = _lookback_masks(targets, period - 1, lookback_months)
                    try:
                        b_version_idx += 1
                        chal_version = f"R{b_version_idx}"
                        challenger = _build_replay_model(
                            version=chal_version,
                            targets_df=targets,
                            train_mask=lb_train_m,
                            valid_mask=lb_valid_m,
                            history_df=df,
                            con=con,
                            cfg=cfg,
                            param_grid=fast_grid,
                        )
                        retrained = True
                        chal_m, _, _ = _score_month(
                            challenger,
                            month_targets,
                            df,
                            con,
                            drift_cache=drift_cache,
                            month_str=month_str,
                            compute_drift=False,
                        )
                        if _passes_promotion_gate(chal_m, m_model, m_b0, cfg):
                            promoted = True
                            next_active = challenger
                        else:
                            next_active = active_model
                    except ValueError as exc:
                        logger.warning("Skipping Policy B retrain after %s: %s", month_str, exc)
                        next_active = active_model
                else:
                    next_active = active_model

                metrics_rows.append(
                    _metrics_row(
                        policy=policy,
                        month=month_str,
                        m_model=m_model,
                        m_b0=m_b0,
                        model_version=active_model.version,
                        retrained=retrained,
                        promoted=promoted,
                    )
                )
                active_model = next_active
    finally:
        con.close()

    metrics_df = pd.DataFrame(metrics_rows, columns=list(METRICS_COLUMNS))
    alerts_df = pd.DataFrame(alert_rows, columns=list(ALERTS_COLUMNS))

    metrics_csv = out_dir / "replay_metrics.csv"
    alerts_csv = out_dir / "replay_alerts.csv"
    metrics_df.to_csv(metrics_csv, index=False)
    alerts_df.to_csv(alerts_csv, index=False)

    charts = _plot_replay_charts(metrics_df, alerts_df, out_dir, cfg)
    html_path = _write_replay_html(metrics_df, alerts_df, out_dir / "replay_report.html")
    summary_path = generate_replay_summary(metrics_csv, alerts_csv, out_dir / "replay_summary.md")

    logger.info(
        "Replay complete: %d metric rows, %d alerts -> %s",
        len(metrics_df),
        len(alerts_df),
        out_dir,
    )
    return {
        "output_dir": str(out_dir),
        "metrics_csv": str(metrics_csv),
        "alerts_csv": str(alerts_csv),
        "report_html": str(html_path),
        "summary_md": str(summary_path),
        "charts": {k: str(v) for k, v in charts.items()},
        "n_metric_rows": int(len(metrics_df)),
        "n_alerts": int(len(alerts_df)),
        "policies": list(policies),
    }
