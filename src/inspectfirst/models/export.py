"""Export @champion model, calibrator, metadata, and reference sample to artifacts/champion/."""

from __future__ import annotations

import csv
import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import mlflow.lightgbm
import pandas as pd
from mlflow.tracking import MlflowClient

from inspectfirst.config import Settings
from inspectfirst.features.build import FEATURE_NAMES, FEATURES
from inspectfirst.logs import get_logger
from inspectfirst.models.baselines import score_b0
from inspectfirst.models.calibration import apply_calibrator, save_calibrator
from inspectfirst.models.evaluate import compute_classification_metrics, prepare_lgbm_features
from inspectfirst.models.train import get_git_sha, resolve_mlflow_tracking_uri

logger = get_logger(__name__)

MAX_CHAMPION_DIR_BYTES = 20 * 1024 * 1024
MAX_REFERENCE_ROWS = 20_000


def export_champion(
    cfg: Settings,
    *,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Export @champion from MLflow to artifacts/champion/ and append champion_history.csv."""
    feat_path = cfg.paths.data_dir / "features" / "training.parquet"
    meta_path = cfg.paths.data_dir / "features" / "feature_metadata.json"
    if not feat_path.exists() or not meta_path.exists():
        raise FileNotFoundError("Training features not found. Run `inspectfirst features` first.")

    df = pd.read_parquet(feat_path)
    feat_meta = json.loads(meta_path.read_text(encoding="utf-8"))

    ingest_manifest_path = cfg.paths.reports_dir / "validation" / "latest_ingest.json"
    ingest_manifest: dict[str, Any] = {}
    if ingest_manifest_path.exists():
        ingest_manifest = json.loads(ingest_manifest_path.read_text(encoding="utf-8"))

    tracking_uri = resolve_mlflow_tracking_uri(cfg)
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    model_name = cfg.mlflow.registered_model

    champ_mv = client.get_model_version_by_alias(model_name, "champion")
    run_id = str(champ_mv.run_id)
    run_obj = client.get_run(run_id)
    booster = mlflow.lightgbm.load_model(f"models:/{model_name}@champion")

    with tempfile.TemporaryDirectory() as tmpdir:
        cal_file = client.download_artifacts(
            run_id, "model_extras/challenger_calibrator.json", tmpdir
        )
        calibrator = json.loads(Path(cal_file).read_text(encoding="utf-8"))

    target_dir = output_dir or (cfg.paths.artifacts_dir / "champion")
    target_dir.mkdir(parents=True, exist_ok=True)

    booster.save_model(str(target_dir / "model.txt"))
    save_calibrator(calibrator, target_dir / "calibrator.json")

    facility_levels = feat_meta["feature_config"]["facility_levels"]

    # Compute test metrics including B0's for the CI model gate check
    test_df = df.loc[df["split"] == "test"].copy().reset_index(drop=True)
    x_test = prepare_lgbm_features(test_df, facility_levels)
    test_probs = apply_calibrator(booster.predict(x_test), calibrator)
    y_test = test_df["label"].to_numpy(dtype=int)
    ties = test_df["inspection_id"].to_numpy()
    fracs = cfg.evaluation.top_fractions

    m2_test = compute_classification_metrics(
        y_test, test_probs, is_probability=True, top_fractions=fracs, tie_breaker=ties
    )
    b0_test = compute_classification_metrics(
        y_test, score_b0(test_df), is_probability=False, top_fractions=fracs, tie_breaker=ties
    )

    # Reference sample (up to 20,000 rows from training window + calibrated scores)
    train_df = df.loc[df["split"] == "train"].copy().reset_index(drop=True)
    if len(train_df) > MAX_REFERENCE_ROWS:
        train_df = train_df.sample(n=MAX_REFERENCE_ROWS, random_state=cfg.project.seed).reset_index(
            drop=True
        )
    x_ref = prepare_lgbm_features(train_df, facility_levels)
    ref_df = x_ref.copy()
    ref_df["score"] = apply_calibrator(booster.predict(x_ref), calibrator)
    ref_df.to_parquet(target_dir / "reference_sample.parquet", index=False)

    created_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    git_sha = run_obj.data.params.get("git_sha") or get_git_sha()
    snapshot_hash = ingest_manifest.get("snapshot_hash") or run_obj.data.params.get(
        "snapshot_hash", "unknown"
    )
    data_max_date = feat_meta["windows"]["data_max_date"]
    mlflow_model_id = getattr(champ_mv, "model_id", "") or run_obj.data.params.get("model_id", "")

    metadata = {
        "model_name": model_name,
        "model_version": str(champ_mv.version),
        "mlflow_run_id": run_id,
        "mlflow_model_id": str(mlflow_model_id),
        "created_at": created_at,
        "git_sha": git_sha,
        "snapshot_hash": snapshot_hash,
        "data_max_date": data_max_date,
        "windows": feat_meta["windows"],
        "feature_names": list(FEATURE_NAMES),
        "feature_dtypes": FEATURES,
        "feature_config": feat_meta["feature_config"],
        "facility_levels": list(facility_levels),
        "base_fail_rate": float(feat_meta["feature_config"]["base_fail_rate"]),
        "metrics": {
            "test": m2_test,
            "b0_test": b0_test,
            "pr_auc_gain_over_b0": round(float(m2_test["pr_auc"]) - float(b0_test["pr_auc"]), 6),
        },
        "alerts": cfg.monitoring.alerts.model_dump(),
        "reference_rows": int(len(ref_df)),
    }
    (target_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    total_bytes = sum(p.stat().st_size for p in target_dir.rglob("*") if p.is_file())
    if total_bytes > MAX_CHAMPION_DIR_BYTES:
        mb = total_bytes / (1024 * 1024)
        raise RuntimeError(f"Exported champion directory exceeds 20 MB limit ({mb:.2f} MB).")

    history_path = target_dir.parent / "champion_history.csv"
    write_header = not history_path.exists()
    with history_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        if write_header:
            writer.writerow(
                [
                    "exported_at",
                    "model_version",
                    "mlflow_run_id",
                    "snapshot_hash",
                    "data_max_date",
                    "test_pr_auc",
                    "test_b0_pr_auc",
                    "test_brier_score",
                    "test_lift_at_10",
                    "git_sha",
                ]
            )
        writer.writerow(
            [
                created_at,
                metadata["model_version"],
                run_id,
                snapshot_hash,
                data_max_date,
                m2_test["pr_auc"],
                b0_test["pr_auc"],
                m2_test["brier_score"],
                m2_test["lift_at_10"],
                git_sha,
            ]
        )

    logger.info(
        "Exported @champion v%s to %s (%.2f MB)",
        champ_mv.version,
        target_dir,
        total_bytes / (1024 * 1024),
    )
    return {
        "output_dir": str(target_dir),
        "model_version": str(champ_mv.version),
        "size_mb": round(total_bytes / (1024 * 1024), 3),
        "metadata": metadata,
    }
