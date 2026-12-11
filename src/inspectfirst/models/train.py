"""Model training pipeline: B0, B1, Logistic Regression (M1), and LightGBM (M2) + MLflow."""

from __future__ import annotations

import itertools
import json
import os
import subprocess
from typing import Any

import joblib
import lightgbm as lgb
import mlflow
import mlflow.lightgbm
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from inspectfirst.config import Settings
from inspectfirst.features.build import FEATURE_NAMES
from inspectfirst.logs import get_logger
from inspectfirst.models.baselines import B0_LABEL, B1_LABEL, score_b0, score_b1
from inspectfirst.models.calibration import fit_isotonic_calibrator, save_calibrator
from inspectfirst.models.evaluate import compute_classification_metrics, prepare_lgbm_features

logger = get_logger(__name__)

NUMERIC_FEATURES: list[str] = [
    f for f in FEATURE_NAMES if f not in ("last_result", "facility_group")
]
CATEGORICAL_FEATURES: list[str] = ["last_result", "facility_group"]


def get_git_sha() -> str:
    """Return current HEAD commit SHA or 'unknown' if git is unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        )
        return out.strip()
    except Exception:
        return "unknown"


def resolve_mlflow_tracking_uri(cfg: Settings) -> str:
    """Resolve MLflow tracking URI from env or default Compose server."""
    env_uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    if env_uri:
        return env_uri
    return "http://localhost:5000"


def _build_logreg_pipeline(c_val: float, seed: int) -> Pipeline:
    """Create the preprocessing + LogisticRegression pipeline for M1."""
    num_pipe = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    prep = ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ]
    )
    clf = LogisticRegression(C=c_val, max_iter=1000, random_state=seed)
    return Pipeline(steps=[("prep", prep), ("clf", clf)])


def _common_run_params(
    cfg: Settings,
    feat_meta: dict[str, Any],
    ingest_manifest: dict[str, Any],
    git_sha: str,
) -> dict[str, Any]:
    """Build common metadata parameters logged to every MLflow run."""
    params = cfg.flatten()
    windows = feat_meta["windows"]
    split_counts = feat_meta["split_counts"]
    params.update(
        {
            "git_sha": git_sha,
            "snapshot_hash": ingest_manifest.get("snapshot_hash", "unknown"),
            "data_max_date": windows.get("data_max_date", "unknown"),
            "train_window": f"{windows['train_start']}..{windows['train_end']}",
            "valid_window": f"{windows['valid_start']}..{windows['valid_end']}",
            "test_window": f"{windows['test_start']}..{windows['test_end']}",
            "n_train": split_counts.get("train", 0),
            "n_valid": split_counts.get("valid", 0),
            "n_test": split_counts.get("test", 0),
            "features": ",".join(FEATURE_NAMES),
        }
    )
    return params


def run_training(cfg: Settings) -> dict[str, Any]:
    """Train baselines and models, select on valid PR-AUC, log to MLflow, tag @challenger."""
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

    train_df = df.loc[df["split"] == "train"].copy().reset_index(drop=True)
    valid_df = df.loc[df["split"] == "valid"].copy().reset_index(drop=True)
    if train_df.empty or valid_df.empty:
        raise ValueError("Both train and valid splits must be non-empty.")

    y_train = train_df["label"].to_numpy(dtype=int)
    y_valid = valid_df["label"].to_numpy(dtype=int)
    valid_ties = valid_df["inspection_id"].to_numpy()
    fracs = cfg.evaluation.top_fractions

    tracking_uri = resolve_mlflow_tracking_uri(cfg)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment)
    git_sha = get_git_sha()
    base_params = _common_run_params(cfg, feat_meta, ingest_manifest, git_sha)

    metrics_dir = cfg.paths.reports_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    valid_summary: dict[str, Any] = {}

    # 1. B0 (status-quo proxy)
    b0_valid_scores = score_b0(valid_df)
    b0_valid_metrics = compute_classification_metrics(
        y_valid, b0_valid_scores, is_probability=False, top_fractions=fracs, tie_breaker=valid_ties
    )
    with mlflow.start_run(run_name="B0_status_quo_proxy"):
        mlflow.log_params({**base_params, "model_family": "B0", "model_label": B0_LABEL})
        mlflow.log_metrics(
            {f"valid_{k}": float(v) for k, v in b0_valid_metrics.items() if v is not None}
        )
    valid_summary["B0"] = {"label": B0_LABEL, **b0_valid_metrics}

    # 2. B1 (last-fail heuristic)
    b1_valid_scores = score_b1(valid_df)
    b1_valid_metrics = compute_classification_metrics(
        y_valid, b1_valid_scores, is_probability=False, top_fractions=fracs, tie_breaker=valid_ties
    )
    with mlflow.start_run(run_name="B1_last_fail_rule"):
        mlflow.log_params({**base_params, "model_family": "B1", "model_label": B1_LABEL})
        mlflow.log_metrics(
            {f"valid_{k}": float(v) for k, v in b1_valid_metrics.items() if v is not None}
        )
    valid_summary["B1"] = {"label": B1_LABEL, **b1_valid_metrics}

    # 3. M1 (Logistic Regression)
    x_train_raw = train_df[list(FEATURE_NAMES)].copy()
    x_valid_raw = valid_df[list(FEATURE_NAMES)].copy()
    for col in CATEGORICAL_FEATURES:
        x_train_raw[col] = x_train_raw[col].astype(str)
        x_valid_raw[col] = x_valid_raw[col].astype(str)

    best_m1_c: float | None = None
    best_m1_pipe: Pipeline | None = None
    best_m1_cal: dict[str, Any] | None = None
    best_m1_metrics: dict[str, Any] = {}
    best_m1_pr_auc = -1.0

    for c_val in cfg.models.logreg_C:
        pipe = _build_logreg_pipeline(float(c_val), cfg.project.seed)
        pipe.fit(x_train_raw, y_train)
        raw_probs = pipe.predict_proba(x_valid_raw)[:, 1]
        cal = fit_isotonic_calibrator(raw_probs, y_valid)
        from inspectfirst.models.calibration import apply_calibrator

        cal_probs = apply_calibrator(raw_probs, cal)
        m = compute_classification_metrics(
            y_valid, cal_probs, is_probability=True, top_fractions=fracs, tie_breaker=valid_ties
        )
        if float(m["pr_auc"]) > best_m1_pr_auc:
            best_m1_pr_auc = float(m["pr_auc"])
            best_m1_c = float(c_val)
            best_m1_pipe = pipe
            best_m1_cal = cal
            best_m1_metrics = m

    m1_bundle_path = metrics_dir / "m1_bundle.joblib"
    joblib.dump({"pipeline": best_m1_pipe, "calibrator": best_m1_cal}, m1_bundle_path)

    with mlflow.start_run(run_name="M1_logistic_regression"):
        mlflow.log_params({**base_params, "model_family": "M1", "best_C": best_m1_c})
        mlflow.log_metrics(
            {f"valid_{k}": float(v) for k, v in best_m1_metrics.items() if v is not None}
        )
        m1_sample = x_valid_raw.head(5)
        m1_sig = infer_signature(m1_sample, best_m1_pipe.predict_proba(m1_sample)[:, 1])
        mlflow.sklearn.log_model(
            best_m1_pipe,
            name="model",
            input_example=x_valid_raw.head(5),
            signature=m1_sig,
            serialization_format="cloudpickle",
        )
    valid_summary["M1"] = {"label": f"M1 (LogReg C={best_m1_c})", **best_m1_metrics}

    # 4. M2 (LightGBM grid + early stopping + isotonic calibration)
    facility_levels = feat_meta["feature_config"]["facility_levels"]
    x_train_lgb = prepare_lgbm_features(train_df, facility_levels)
    x_valid_lgb = prepare_lgbm_features(valid_df, facility_levels)

    dtrain = lgb.Dataset(x_train_lgb, label=y_train, free_raw_data=False)
    dvalid = lgb.Dataset(x_valid_lgb, label=y_valid, reference=dtrain, free_raw_data=False)

    grid = list(
        itertools.product(
            cfg.models.lgbm_grid.num_leaves,
            cfg.models.lgbm_grid.learning_rate,
            cfg.models.lgbm_grid.min_child_samples,
        )
    )

    best_booster: lgb.Booster | None = None
    best_lgb_params: dict[str, Any] = {}
    best_lgb_cal: dict[str, Any] = {}
    best_lgb_metrics: dict[str, Any] = {}
    best_lgb_pr_auc = -1.0

    for num_leaves, lr, min_child in grid:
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
        raw_valid = booster.predict(x_valid_lgb)
        cal = fit_isotonic_calibrator(raw_valid, y_valid)
        from inspectfirst.models.calibration import apply_calibrator

        cal_valid = apply_calibrator(raw_valid, cal)
        m = compute_classification_metrics(
            y_valid, cal_valid, is_probability=True, top_fractions=fracs, tie_breaker=valid_ties
        )
        logger.info(
            "LightGBM grid (leaves=%d, lr=%.3f, min_child=%d, iter=%d): valid PR-AUC=%.4f",
            num_leaves,
            lr,
            min_child,
            booster.best_iteration,
            m["pr_auc"],
        )
        if float(m["pr_auc"]) > best_lgb_pr_auc:
            best_lgb_pr_auc = float(m["pr_auc"])
            best_booster = booster
            best_lgb_params = {**lgb_params, "best_iteration": int(booster.best_iteration)}
            best_lgb_cal = cal
            best_lgb_metrics = m

    assert best_booster is not None
    booster_path = metrics_dir / "challenger_model.txt"
    best_booster.save_model(str(booster_path))
    calibrator_path = metrics_dir / "challenger_calibrator.json"
    save_calibrator(best_lgb_cal, calibrator_path)
    valid_summary["M2"] = {"label": "M2 (LightGBM + Isotonic)", **best_lgb_metrics}

    valid_json_path = metrics_dir / "valid_metrics.json"
    valid_json_path.write_text(json.dumps(valid_summary, indent=2), encoding="utf-8")

    with mlflow.start_run(run_name="M2_lightgbm_challenger") as run:
        mlflow.log_params(
            {
                **base_params,
                "model_family": "M2_lightgbm",
                "lgbm_num_leaves": best_lgb_params["num_leaves"],
                "lgbm_learning_rate": best_lgb_params["learning_rate"],
                "lgbm_min_child_samples": best_lgb_params["min_child_samples"],
                "lgbm_best_iteration": best_lgb_params["best_iteration"],
            }
        )
        mlflow.log_metrics(
            {f"valid_{k}": float(v) for k, v in best_lgb_metrics.items() if v is not None}
        )
        mlflow.log_artifact(str(calibrator_path), artifact_path="model_extras")
        mlflow.log_artifact(str(meta_path), artifact_path="model_extras")
        mlflow.log_artifact(str(valid_json_path), artifact_path="evaluation")

        sample_x = x_valid_lgb.head(5)
        sig = infer_signature(sample_x, best_booster.predict(sample_x))
        model_info = mlflow.lightgbm.log_model(
            best_booster,
            name="model",
            input_example=sample_x,
            signature=sig,
            registered_model_name=cfg.mlflow.registered_model,
        )
        challenger_run_id = run.info.run_id
        model_id = getattr(model_info, "model_id", None)
        reg_version = getattr(model_info, "registered_model_version", None)

    client = MlflowClient(tracking_uri=tracking_uri)
    if reg_version is None:
        versions = client.search_model_versions(
            f"name='{cfg.mlflow.registered_model}' and run_id='{challenger_run_id}'"
        )
        if not versions:
            raise RuntimeError("Failed to locate registered model version after MLflow log_model.")
        reg_version = max(versions, key=lambda v: int(v.version)).version

    client.set_registered_model_alias(
        name=cfg.mlflow.registered_model,
        alias="challenger",
        version=str(reg_version),
    )

    train_summary = {
        "tracking_uri": tracking_uri,
        "registered_model": cfg.mlflow.registered_model,
        "challenger_version": str(reg_version),
        "challenger_run_id": challenger_run_id,
        "challenger_model_id": str(model_id or ""),
        "git_sha": git_sha,
        "snapshot_hash": ingest_manifest.get("snapshot_hash", "unknown"),
        "data_max_date": feat_meta["windows"]["data_max_date"],
        "booster_path": str(booster_path),
        "calibrator_path": str(calibrator_path),
        "m1_pipeline_path": str(m1_bundle_path),
        "valid_metrics": valid_summary,
    }
    (metrics_dir / "latest_train_run.json").write_text(
        json.dumps(train_summary, indent=2), encoding="utf-8"
    )

    logger.info(
        "Registered %s v%s (@challenger); valid PR-AUC: B0=%.4f, B1=%.4f, M1=%.4f, M2=%.4f",
        cfg.mlflow.registered_model,
        reg_version,
        b0_valid_metrics["pr_auc"],
        b1_valid_metrics["pr_auc"],
        best_m1_metrics["pr_auc"],
        best_lgb_metrics["pr_auc"],
    )
    return train_summary
