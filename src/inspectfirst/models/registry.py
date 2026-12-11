"""MLflow model registry promotion gate for @challenger -> @champion."""

from __future__ import annotations

import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import mlflow.lightgbm
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from inspectfirst.config import Settings
from inspectfirst.logs import get_logger
from inspectfirst.models.baselines import score_b0
from inspectfirst.models.calibration import apply_calibrator
from inspectfirst.models.evaluate import compute_classification_metrics, prepare_lgbm_features
from inspectfirst.models.export import export_champion
from inspectfirst.models.train import resolve_mlflow_tracking_uri

logger = get_logger(__name__)


def _evaluate_registered_version(
    client: MlflowClient,
    model_name: str,
    version: str,
    run_id: str,
    test_df: pd.DataFrame,
    facility_levels: list[str],
    top_fractions: list[float],
) -> dict[str, Any]:
    """Load an MLflow LightGBM model version + calibrator and evaluate on test_df."""
    booster = mlflow.lightgbm.load_model(f"models:/{model_name}/{version}")
    with tempfile.TemporaryDirectory() as tmpdir:
        cal_file = client.download_artifacts(
            run_id, "model_extras/challenger_calibrator.json", tmpdir
        )
        calibrator = json.loads(Path(cal_file).read_text(encoding="utf-8"))

    x_test = prepare_lgbm_features(test_df, facility_levels)
    raw = booster.predict(x_test)
    probs = apply_calibrator(raw, calibrator)
    y_test = test_df["label"].to_numpy(dtype=int)
    ties = test_df["inspection_id"].to_numpy()
    return compute_classification_metrics(
        y_test, probs, is_probability=True, top_fractions=top_fractions, tie_breaker=ties
    )


def _append_force_decision(decisions_path: Path, reason: str, challenger_version: str) -> None:
    """Append a dated override entry to DECISIONS.md when --force is used."""
    date_str = datetime.now(UTC).strftime("%Y-%m-%d")
    entry = (
        f"\n---\n\n## {date_str} — Forced Promotion of Model v{challenger_version}\n"
        f"- **Context:** `inspectfirst promote --force` for challenger v{challenger_version}.\n"
        f"- **Decision:** Bypass promotion gate and promote v{challenger_version} to `@champion`.\n"
        f"- **Evidence:** Operator-supplied reason: {reason}\n"
        f"- **Consequences:** `artifacts/champion/` reflects v{challenger_version} override.\n"
    )
    if decisions_path.exists():
        existing = decisions_path.read_text(encoding="utf-8")
        decisions_path.write_text(existing.rstrip() + "\n" + entry, encoding="utf-8")
    else:
        decisions_path.write_text("# InspectFirst Decision Log\n" + entry, encoding="utf-8")


def promote_challenger(
    cfg: Settings,
    *,
    force: bool = False,
    reason: str | None = None,
    decisions_path: Path = Path("DECISIONS.md"),
) -> dict[str, Any]:
    """Evaluate @challenger against B0 and current @champion; promote & export on pass."""
    if force and not reason:
        raise ValueError("--force requires --reason")

    feat_path = cfg.paths.data_dir / "features" / "training.parquet"
    meta_path = cfg.paths.data_dir / "features" / "feature_metadata.json"
    if not feat_path.exists() or not meta_path.exists():
        raise FileNotFoundError("Training features not found. Run `inspectfirst features` first.")

    df = pd.read_parquet(feat_path)
    feat_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    test_df = df.loc[df["split"] == "test"].copy().reset_index(drop=True)
    if test_df.empty:
        raise ValueError("Test split is empty.")

    tracking_uri = resolve_mlflow_tracking_uri(cfg)
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    model_name = cfg.mlflow.registered_model

    challenger_mv = client.get_model_version_by_alias(model_name, "challenger")
    facility_levels = feat_meta["feature_config"]["facility_levels"]
    fracs = cfg.evaluation.top_fractions

    y_test = test_df["label"].to_numpy(dtype=int)
    ties = test_df["inspection_id"].to_numpy()
    b0_metrics = compute_classification_metrics(
        y_test, score_b0(test_df), is_probability=False, top_fractions=fracs, tie_breaker=ties
    )

    ch_metrics = _evaluate_registered_version(
        client,
        model_name,
        str(challenger_mv.version),
        str(challenger_mv.run_id),
        test_df,
        facility_levels,
        fracs,
    )

    try:
        champion_mv = client.get_model_version_by_alias(model_name, "champion")
    except MlflowException:
        champion_mv = None

    champ_metrics: dict[str, Any] | None = None
    if champion_mv is not None:
        champ_metrics = _evaluate_registered_version(
            client,
            model_name,
            str(champion_mv.version),
            str(champion_mv.run_id),
            test_df,
            facility_levels,
            fracs,
        )

    b0_gain = float(ch_metrics["pr_auc"]) - float(b0_metrics["pr_auc"])
    beats_b0 = b0_gain >= cfg.promotion.min_gain_over_b0_pr_auc

    checks: dict[str, Any] = {
        "beats_b0_pr_auc": beats_b0,
        "b0_pr_auc_gain": round(b0_gain, 6),
        "min_gain_over_b0_pr_auc": cfg.promotion.min_gain_over_b0_pr_auc,
    }

    if champ_metrics is not None:
        pr_ok = (
            float(ch_metrics["pr_auc"])
            >= float(champ_metrics["pr_auc"]) - cfg.promotion.pr_auc_tolerance
        )
        brier_ok = (
            float(ch_metrics["brier_score"])
            <= float(champ_metrics["brier_score"]) + cfg.promotion.brier_tolerance
        )
        lift_ok = (
            float(ch_metrics["lift_at_10"])
            >= float(champ_metrics["lift_at_10"]) - cfg.promotion.lift_tolerance
        )
        checks.update(
            {
                "pr_auc_vs_champion": pr_ok,
                "brier_vs_champion": brier_ok,
                "lift_top10_vs_champion": lift_ok,
            }
        )
        gate_passed = bool(beats_b0 and pr_ok and brier_ok and lift_ok)
    else:
        gate_passed = bool(beats_b0)

    promoted = bool(gate_passed or force)
    ts_label = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    promo_dir = cfg.paths.reports_dir / "promotion"
    promo_dir.mkdir(parents=True, exist_ok=True)
    promo_path = promo_dir / f"{ts_label}.json"

    report = {
        "timestamp_utc": ts_label,
        "challenger_version": str(challenger_mv.version),
        "challenger_run_id": str(challenger_mv.run_id),
        "previous_champion_version": str(champion_mv.version) if champion_mv else None,
        "b0_metrics": b0_metrics,
        "challenger_metrics": ch_metrics,
        "champion_metrics": champ_metrics,
        "checks": checks,
        "gate_passed": gate_passed,
        "forced": force,
        "force_reason": reason,
        "promoted": promoted,
    }
    promo_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if promoted:
        if force and reason:
            _append_force_decision(decisions_path, reason, str(challenger_mv.version))
        client.set_registered_model_alias(
            name=model_name,
            alias="champion",
            version=str(challenger_mv.version),
        )
        export_info = export_champion(cfg)
        report["export"] = export_info
        logger.info("Promoted %s v%s to @champion and exported.", model_name, challenger_mv.version)
    else:
        logger.warning(
            "Promotion gate rejected challenger v%s (%s).", challenger_mv.version, checks
        )

    return report
