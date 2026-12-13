"""Data drift (Evidently DataDriftPreset) and prediction score PSI calculations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pandas.core.dtypes.common as _pd_common

from inspectfirst.features.build import FEATURE_NAMES
from inspectfirst.logs import get_logger

logger = get_logger(__name__)

# Evidently 0.7.23 imports `infer_dtype_from_object`, removed in pandas 3.x.
if not hasattr(_pd_common, "infer_dtype_from_object"):
    _pd_common.infer_dtype_from_object = pd.api.types.infer_dtype  # type: ignore[attr-defined]


def _is_column_drifted(method: str, value: float | None, threshold: float | None) -> bool:
    """Interpret an Evidently ValueDrift statistic against its threshold."""
    if value is None or threshold is None or np.isnan(value):
        return False
    method_lower = method.lower()
    if "p_value" in method_lower or "p-value" in method_lower:
        return bool(float(value) < float(threshold))
    return bool(float(value) >= float(threshold))


def compute_data_drift(
    current_df: pd.DataFrame,
    reference_df: pd.DataFrame,
    html_path: Path,
    json_path: Path | None = None,
) -> dict[str, Any]:
    """Run Evidently `DataDriftPreset` on feature columns and save HTML/JSON outputs.

    Note: Evidently 0.7.x takes `(current_df, reference_df)` in that order.
    """
    feature_cols = [
        col for col in FEATURE_NAMES if col in current_df.columns and col in reference_df.columns
    ]
    valid_cols = [
        col
        for col in feature_cols
        if not current_df[col].isna().all() and not reference_df[col].isna().all()
    ]
    skipped_null_cols = [col for col in feature_cols if col not in valid_cols]
    cur = current_df[valid_cols].reset_index(drop=True).copy()
    ref = reference_df[valid_cols].reset_index(drop=True).copy()

    html_path.parent.mkdir(parents=True, exist_ok=True)

    if cur.empty or ref.empty or not valid_cols:
        summary: dict[str, Any] = {
            "status": "skipped_empty",
            "drift_share": 0.0,
            "drifted_count": 0,
            "n_features": len(feature_cols),
            "drifted_columns": [],
            "skipped_empty_columns": skipped_null_cols,
            "n_current": int(len(current_df)),
            "n_reference": int(len(reference_df)),
            "html_path": str(html_path),
            "columns": {},
        }
        html_path.write_text(
            "<html><body><h1>InspectFirst Data Drift</h1>"
            "<p>Skipped: current or reference dataframe is empty.</p></body></html>",
            encoding="utf-8",
        )
        if json_path is not None:
            json_path.parent.mkdir(parents=True, exist_ok=True)
            json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    from evidently import Report
    from evidently.presets import DataDriftPreset

    snapshot = Report([DataDriftPreset()]).run(cur, ref)
    snapshot.save_html(str(html_path))
    raw_dict = snapshot.dict()

    drift_share = 0.0
    drifted_count = 0
    columns_detail: dict[str, dict[str, Any]] = {}
    drifted_columns: list[str] = []

    for metric in raw_dict.get("metrics", []):
        cfg_block = metric.get("config", {})
        metric_type = str(cfg_block.get("type", ""))
        val = metric.get("value")

        if metric_type.endswith("DriftedColumnsCount") and isinstance(val, dict):
            drift_share = float(val.get("share", 0.0) or 0.0)
            drifted_count = int(round(float(val.get("count", 0.0) or 0.0)))
        elif metric_type.endswith("ValueDrift"):
            col_name = str(cfg_block.get("column", ""))
            method = str(cfg_block.get("method", ""))
            threshold_raw = cfg_block.get("threshold")
            threshold = float(threshold_raw) if threshold_raw is not None else None
            num_val = float(val) if isinstance(val, (int, float)) else None
            drifted = _is_column_drifted(method, num_val, threshold)
            if col_name:
                columns_detail[col_name] = {
                    "method": method,
                    "threshold": threshold,
                    "value": round(num_val, 8) if num_val is not None else None,
                    "drifted": drifted,
                }
                if drifted:
                    drifted_columns.append(col_name)

    if not columns_detail and drifted_count == 0:
        logger.warning("Evidently report returned no ValueDrift metrics.")
    elif drifted_count == 0 and drifted_columns:
        drifted_count = len(drifted_columns)
        drift_share = drifted_count / len(valid_cols)

    summary = {
        "status": "ok",
        "drift_share": round(float(drift_share), 6),
        "drifted_count": int(drifted_count),
        "n_features": len(valid_cols),
        "drifted_columns": sorted(drifted_columns),
        "skipped_empty_columns": skipped_null_cols,
        "n_current": int(len(cur)),
        "n_reference": int(len(ref)),
        "html_path": str(html_path),
        "columns": columns_detail,
    }

    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def compute_score_psi(
    reference_scores: np.ndarray | pd.Series | list[float],
    current_scores: np.ndarray | pd.Series | list[float],
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) on calibrated score distributions.

    Uses `n_bins` quantile bin edges derived from `reference_scores` and epsilon
    smoothing so `log(0)` never occurs.
    """
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")

    ref = np.asarray(reference_scores, dtype=float)
    cur = np.asarray(current_scores, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]

    if ref.size == 0 or cur.size == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))

    if edges.size < 2:
        val = float(edges[0])
        bin_edges = np.array([-np.inf, val - 1e-9, val + 1e-9, np.inf], dtype=float)
    else:
        bin_edges = edges.astype(float)
        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=bin_edges)
    cur_counts, _ = np.histogram(cur, bins=bin_edges)

    ref_props = ref_counts.astype(float) / float(ref.size)
    cur_props = cur_counts.astype(float) / float(cur.size)

    ref_smooth = ref_props + eps
    cur_smooth = cur_props + eps
    ref_smooth = ref_smooth / ref_smooth.sum()
    cur_smooth = cur_smooth / cur_smooth.sum()

    psi = float(np.sum((cur_smooth - ref_smooth) * np.log(cur_smooth / ref_smooth)))
    return round(max(0.0, psi), 6)
