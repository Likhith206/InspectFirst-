"""Evaluation metrics, calibration curves, slice fairness checks, and feature importance."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from inspectfirst.config import Settings
from inspectfirst.features.build import FEATURE_NAMES
from inspectfirst.logs import get_logger
from inspectfirst.models.baselines import B0_LABEL, B1_LABEL, score_b0, score_b1
from inspectfirst.models.calibration import apply_calibrator
from inspectfirst.models.replay_metrics import compute_replay_metrics

logger = get_logger(__name__)


def precision_and_lift_at_fraction(
    y_true: np.ndarray,
    scores: np.ndarray,
    fraction: float,
    tie_breaker: np.ndarray | None = None,
) -> tuple[float, float]:
    """Compute top-k% precision and lift with deterministic tie breaking."""
    n = len(y_true)
    if n == 0:
        return 0.0, 0.0
    k = max(1, int(round(n * fraction)))
    y_arr = np.asarray(y_true, dtype=float)
    s_arr = np.asarray(scores, dtype=float)
    if tie_breaker is not None:
        tb = np.asarray(tie_breaker)
        order = np.lexsort((tb, -s_arr))
    else:
        order = np.argsort(-s_arr, kind="mergesort")
    top_idx = order[:k]
    precision = float(y_arr[top_idx].mean())
    base_rate = float(y_arr.mean())
    lift = float(precision / base_rate) if base_rate > 0 else 0.0
    return precision, lift


def compute_classification_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    is_probability: bool,
    top_fractions: list[float] | None = None,
    tie_breaker: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute PR-AUC, ROC-AUC, Brier (if probability), and top-fraction precision/lift."""
    y_arr = np.asarray(y_true, dtype=int)
    s_arr = np.asarray(scores, dtype=float)
    fractions = top_fractions or [0.10, 0.20]

    base_rate = float(y_arr.mean()) if len(y_arr) else 0.0
    has_both = len(np.unique(y_arr)) > 1
    pr_auc = float(average_precision_score(y_arr, s_arr)) if has_both else base_rate
    roc_auc = float(roc_auc_score(y_arr, s_arr)) if has_both else None
    brier = (
        float(brier_score_loss(y_arr, np.clip(s_arr, 0.0, 1.0)))
        if is_probability and len(y_arr) > 0
        else None
    )

    metrics: dict[str, Any] = {
        "n_rows": int(len(y_arr)),
        "n_positives": int(y_arr.sum()),
        "base_fail_rate": round(base_rate, 6),
        "pr_auc": round(pr_auc, 6),
        "roc_auc": round(roc_auc, 6) if roc_auc is not None else None,
        "brier_score": round(brier, 6) if brier is not None else None,
    }

    for frac in fractions:
        pct = int(round(frac * 100))
        prec, lift = precision_and_lift_at_fraction(y_arr, s_arr, frac, tie_breaker=tie_breaker)
        metrics[f"precision_at_{pct}"] = round(prec, 6)
        metrics[f"lift_at_{pct}"] = round(lift, 6)

    return metrics


def plot_calibration_curve(
    models_probs: dict[str, tuple[np.ndarray, np.ndarray]],
    out_path: Path,
    n_bins: int = 10,
) -> Path:
    """Save a 10-bin reliability / calibration plot for probability models."""
    from sklearn.calibration import calibration_curve

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")

    for name, (y_true, probs) in models_probs.items():
        if len(y_true) == 0 or len(np.unique(y_true)) < 2:
            continue
        clipped = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
        prob_true, prob_pred = calibration_curve(
            y_true, clipped, n_bins=n_bins, strategy="quantile"
        )
        ax.plot(prob_pred, prob_true, marker="o", linewidth=1.8, label=name)

    ax.set_title("Test Calibration Curve (10 Quantile Bins)")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Fail Rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def compute_slices(
    df: pd.DataFrame,
    scores: np.ndarray,
    *,
    slice_min_rows: int,
    overall_p10: float,
) -> pd.DataFrame:
    """Evaluate PR-AUC and top-10% precision across community_area (or zip) and facility_group."""
    work = df.copy()
    work["_score"] = np.asarray(scores, dtype=float)

    geo_col = "community_area" if work["community_area"].notna().any() else "zip"
    rows: list[dict[str, Any]] = []

    for dim in (geo_col, "facility_group"):
        grouped = work.groupby(dim, dropna=False, observed=False)
        for slice_val, grp in grouped:
            if len(grp) < slice_min_rows:
                continue
            y_sub = grp["label"].to_numpy(dtype=int)
            s_sub = grp["_score"].to_numpy(dtype=float)
            tb = grp["inspection_id"].to_numpy()
            m = compute_classification_metrics(
                y_sub, s_sub, is_probability=True, top_fractions=[0.10], tie_breaker=tb
            )
            p10 = float(m["precision_at_10"])
            rel_diff = abs(p10 - overall_p10) / overall_p10 if overall_p10 > 0 else 0.0
            rows.append(
                {
                    "slice_dim": dim,
                    "slice_value": "<missing>" if pd.isna(slice_val) else str(slice_val),
                    "n_rows": int(m["n_rows"]),
                    "n_positives": int(m["n_positives"]),
                    "base_fail_rate": float(m["base_fail_rate"]),
                    "pr_auc": float(m["pr_auc"]),
                    "precision_at_10": p10,
                    "lift_at_10": float(m["lift_at_10"]),
                    "rel_diff_from_overall_p10": round(float(rel_diff), 4),
                    "flagged_gt_50pct": bool(rel_diff > 0.50),
                }
            )

    if not rows:
        return pd.DataFrame(
            columns=[
                "slice_dim",
                "slice_value",
                "n_rows",
                "n_positives",
                "base_fail_rate",
                "pr_auc",
                "precision_at_10",
                "lift_at_10",
                "rel_diff_from_overall_p10",
                "flagged_gt_50pct",
            ]
        )
    return (
        pd.DataFrame(rows)
        .sort_values(["slice_dim", "n_rows"], ascending=[True, False])
        .reset_index(drop=True)
    )


def compute_lgbm_importance(booster: lgb.Booster, x_df: pd.DataFrame) -> pd.DataFrame:
    """Return gain importance and mean absolute pred_contrib per feature."""
    names = list(booster.feature_name())
    gain = booster.feature_importance(importance_type="gain")
    contribs = booster.predict(x_df[names], pred_contrib=True)
    # Last column of pred_contrib is the bias/intercept term
    mean_abs_contrib = np.abs(contribs[:, :-1]).mean(axis=0)

    return (
        pd.DataFrame(
            {
                "feature": names,
                "gain": [round(float(g), 4) for g in gain],
                "mean_abs_contrib": [round(float(c), 6) for c in mean_abs_contrib],
            }
        )
        .sort_values("gain", ascending=False)
        .reset_index(drop=True)
    )


def prepare_lgbm_features(
    df: pd.DataFrame, facility_levels: list[str] | tuple[str, ...]
) -> pd.DataFrame:
    """Enforce exact LightGBM feature columns and fixed categorical dtypes."""
    from inspectfirst.features.build import LAST_RESULT_LEVELS

    x = df[list(FEATURE_NAMES)].copy()
    x["last_result"] = pd.Categorical(
        x["last_result"].where(x["last_result"].isin(LAST_RESULT_LEVELS), "other"),
        categories=list(LAST_RESULT_LEVELS),
        ordered=False,
    )
    fac_cats = list(dict.fromkeys([*facility_levels, "other"]))
    x["facility_group"] = pd.Categorical(
        x["facility_group"].where(x["facility_group"].isin(fac_cats), "other"),
        categories=fac_cats,
        ordered=False,
    )
    return x


def run_test_evaluation(
    cfg: Settings,
    *,
    run_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate B0, B1, M1 (if available), and @challenger LightGBM on the test window."""
    import joblib

    feat_path = cfg.paths.data_dir / "features" / "training.parquet"
    meta_path = cfg.paths.data_dir / "features" / "feature_metadata.json"
    if not feat_path.exists() or not meta_path.exists():
        raise FileNotFoundError("Training features not found. Run `inspectfirst features` first.")

    df = pd.read_parquet(feat_path)
    feat_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    test_df = df.loc[df["split"] == "test"].copy().reset_index(drop=True)
    if test_df.empty:
        raise ValueError("Test split is empty.")

    metrics_dir = cfg.paths.reports_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    train_summary_path = metrics_dir / "latest_train_run.json"
    if not train_summary_path.exists():
        raise FileNotFoundError("No training run found. Run `inspectfirst train` first.")
    train_summary = json.loads(train_summary_path.read_text(encoding="utf-8"))

    booster_path = Path(train_summary["booster_path"])
    calibrator_path = Path(train_summary["calibrator_path"])
    m1_raw_path = train_summary.get("m1_pipeline_path")
    m1_path = Path(m1_raw_path) if m1_raw_path else None

    booster = lgb.Booster(model_file=str(booster_path))
    calibrator = json.loads(calibrator_path.read_text(encoding="utf-8"))

    y_test = test_df["label"].to_numpy(dtype=int)
    ties = test_df["inspection_id"].to_numpy()
    fracs = cfg.evaluation.top_fractions

    # B0 and B1
    b0_scores = score_b0(test_df)
    b1_scores = score_b1(test_df)
    b0_metrics = compute_classification_metrics(
        y_test, b0_scores, is_probability=False, top_fractions=fracs, tie_breaker=ties
    )
    b1_metrics = compute_classification_metrics(
        y_test, b1_scores, is_probability=False, top_fractions=fracs, tie_breaker=ties
    )

    # M1 (Logistic Regression)
    m1_metrics: dict[str, Any] = {}
    m1_probs: np.ndarray | None = None
    if m1_path is not None and m1_path.exists():
        m1_bundle = joblib.load(m1_path)
        m1_raw = m1_bundle["pipeline"].predict_proba(test_df[list(FEATURE_NAMES)])[:, 1]
        m1_probs = apply_calibrator(m1_raw, m1_bundle["calibrator"])
        m1_metrics = compute_classification_metrics(
            y_test, m1_probs, is_probability=True, top_fractions=fracs, tie_breaker=ties
        )

    # M2 (LightGBM)
    facility_levels = feat_meta["feature_config"]["facility_levels"]
    x_test = prepare_lgbm_features(test_df, facility_levels)
    m2_raw = booster.predict(x_test)
    m2_probs = apply_calibrator(m2_raw, calibrator)
    m2_metrics = compute_classification_metrics(
        y_test, m2_probs, is_probability=True, top_fractions=fracs, tie_breaker=ties
    )

    # Replay metrics (actual order, B0, M2) across monthly and 14-day windows
    sens_days = cfg.evaluation.replay_sensitivity_window_days
    actual_order_scores = (
        -pd.to_datetime(test_df["inspection_date"]).astype("int64").to_numpy(dtype=float)
    )
    replay_monthly = {
        "actual": compute_replay_metrics(test_df, actual_order_scores),
        "b0": compute_replay_metrics(test_df, b0_scores),
        "b1": compute_replay_metrics(test_df, b1_scores),
        "lgbm": compute_replay_metrics(test_df, m2_probs),
    }
    replay_14d = {
        "actual": compute_replay_metrics(test_df, actual_order_scores, window_days=sens_days),
        "b0": compute_replay_metrics(test_df, b0_scores, window_days=sens_days),
        "b1": compute_replay_metrics(test_df, b1_scores, window_days=sens_days),
        "lgbm": compute_replay_metrics(test_df, m2_probs, window_days=sens_days),
    }

    # Calibration plot
    cal_curves: dict[str, tuple[np.ndarray, np.ndarray]] = {"LightGBM (M2)": (y_test, m2_probs)}
    if m1_probs is not None:
        cal_curves["LogisticRegression (M1)"] = (y_test, m1_probs)
    cal_png = plot_calibration_curve(cal_curves, metrics_dir / "calibration_curve.png")

    # Slices
    slices_df = compute_slices(
        test_df,
        m2_probs,
        slice_min_rows=cfg.evaluation.slice_min_rows,
        overall_p10=float(m2_metrics["precision_at_10"]),
    )
    slices_csv = metrics_dir / "slices.csv"
    slices_df.to_csv(slices_csv, index=False)

    # Feature importance
    imp_df = compute_lgbm_importance(booster, x_test)
    imp_csv = metrics_dir / "feature_importance.csv"
    imp_df.to_csv(imp_csv, index=False)

    pr_auc_gain_over_b0 = round(float(m2_metrics["pr_auc"]) - float(b0_metrics["pr_auc"]), 6)
    meets_bar = pr_auc_gain_over_b0 >= cfg.promotion.min_gain_over_b0_pr_auc

    payload = {
        "windows": feat_meta["windows"],
        "models": {
            "B0": {"label": B0_LABEL, **b0_metrics},
            "B1": {"label": B1_LABEL, **b1_metrics},
            "M1": {"label": "M1 (Logistic Regression)", **m1_metrics} if m1_metrics else {},
            "M2": {"label": "M2 (LightGBM + Isotonic)", **m2_metrics},
        },
        "comparison": {
            "lgbm_pr_auc_gain_over_b0": pr_auc_gain_over_b0,
            "min_gain_over_b0_pr_auc": cfg.promotion.min_gain_over_b0_pr_auc,
            "meets_promotion_bar": meets_bar,
        },
        "replay_monthly": replay_monthly,
        "replay_sensitivity_14d": replay_14d,
        "flagged_slices_count": int(slices_df["flagged_gt_50pct"].sum())
        if not slices_df.empty
        else 0,
        "artifacts": {
            "calibration_curve_png": str(cal_png),
            "slices_csv": str(slices_csv),
            "feature_importance_csv": str(imp_csv),
        },
    }

    test_json = metrics_dir / "test_metrics.json"
    test_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Log test metrics & plots back to the challenger MLflow run if tracking URI is available
    if train_summary.get("challenger_run_id"):
        _log_test_results_to_mlflow(
            cfg=cfg,
            run_id=train_summary["challenger_run_id"],
            payload=payload,
            cal_png=cal_png,
            slices_csv=slices_csv,
            imp_csv=imp_csv,
            test_json=test_json,
        )

    logger.info(
        "Test evaluation complete: B0 PR-AUC=%.4f, B1 PR-AUC=%.4f, M2 PR-AUC=%.4f "
        "(gain=+%.4f, meets_bar=%s)",
        b0_metrics["pr_auc"],
        b1_metrics["pr_auc"],
        m2_metrics["pr_auc"],
        pr_auc_gain_over_b0,
        meets_bar,
    )
    return payload


def _log_test_results_to_mlflow(
    *,
    cfg: Settings,
    run_id: str,
    payload: dict[str, Any],
    cal_png: Path,
    slices_csv: Path,
    imp_csv: Path,
    test_json: Path,
) -> None:
    """Attach test metrics and plots to the existing MLflow challenger run."""
    import os

    import mlflow

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI") or "http://localhost:5000"
    mlflow.set_tracking_uri(tracking_uri)
    m2 = payload["models"]["M2"]
    b0 = payload["models"]["B0"]

    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(
            {
                "test_pr_auc": float(m2["pr_auc"]),
                "test_roc_auc": float(m2["roc_auc"] or 0.0),
                "test_brier_score": float(m2["brier_score"] or 0.0),
                "test_precision_at_10": float(m2["precision_at_10"]),
                "test_lift_at_10": float(m2["lift_at_10"]),
                "test_precision_at_20": float(m2["precision_at_20"]),
                "test_lift_at_20": float(m2["lift_at_20"]),
                "test_b0_pr_auc": float(b0["pr_auc"]),
                "test_gain_over_b0_pr_auc": float(
                    payload["comparison"]["lgbm_pr_auc_gain_over_b0"]
                ),
                "test_replay_days_sooner_mean": float(
                    payload["replay_monthly"]["lgbm"]["days_sooner_mean"]
                ),
            }
        )
        mlflow.log_artifact(str(cal_png), artifact_path="evaluation")
        mlflow.log_artifact(str(slices_csv), artifact_path="evaluation")
        mlflow.log_artifact(str(imp_csv), artifact_path="evaluation")
        mlflow.log_artifact(str(test_json), artifact_path="evaluation")
