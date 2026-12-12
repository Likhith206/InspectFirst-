"""Batch scoring runner sharing the exact same ranking path as `/rank`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from inspectfirst.config import Settings
from inspectfirst.logs import get_logger
from inspectfirst.models.predictor import ChampionPredictor
from inspectfirst.serve.pool import rank_pool

logger = get_logger(__name__)


def run_batch_score(
    cfg: Settings,
    *,
    date: str,
    k: int = 100,
    explore: float = 0.0,
    model_dir: Path | None = None,
    processed_path: Path | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Run batch risk ranking for `date` and save Parquet output under data/predictions/."""
    if k < 1 or k > cfg.serving.max_k:
        raise ValueError(f"k must be between 1 and {cfg.serving.max_k}, got {k}")
    if explore < 0.0 or explore > cfg.serving.max_explore:
        raise ValueError(
            f"explore must be between 0.0 and {cfg.serving.max_explore}, got {explore}"
        )

    resolved_model_dir = model_dir or (cfg.paths.artifacts_dir / "champion")
    resolved_data = processed_path or (cfg.paths.data_dir / "processed" / "inspections.parquet")
    if not resolved_data.exists():
        raise FileNotFoundError(f"Processed inspections not found at {resolved_data}")

    predictor = ChampionPredictor.from_dir(resolved_model_dir)
    cols = [
        "inspection_id",
        "license_",
        "inspection_date",
        "inspection_type_norm",
        "facility_type",
        "facility_type_norm",
        "risk",
        "results",
        "violations",
        "dba_name",
        "address",
        "zip",
    ]
    history = pd.read_parquet(resolved_data, columns=cols)
    history["inspection_date"] = pd.to_datetime(history["inspection_date"])
    if getattr(history["inspection_date"].dt, "tz", None) is not None:
        history["inspection_date"] = history["inspection_date"].dt.tz_localize(None)

    max_dt = history["inspection_date"].max().normalize()
    req_dt = pd.Timestamp(date).normalize()
    stale_limit = max_dt + pd.Timedelta(days=cfg.serving.stale_days_allowed)
    if req_dt > stale_limit:
        days = cfg.serving.stale_days_allowed
        raise ValueError(f"data too stale: {date} is > {days} days after {max_dt.date()}")

    items, pool_size = rank_pool(
        history,
        predictor,
        cfg,
        as_of_date=date,
        k=k,
        explore=explore,
    )

    out_df = pd.DataFrame(items)
    if not out_df.empty:
        out_df["reasons_json"] = out_df["reasons"].map(json.dumps)
        out_df["date"] = date
        out_df["model_version"] = str(predictor.metadata["model_version"])

    pred_dir = output_dir or (cfg.paths.data_dir / "predictions" / f"date={date}")
    pred_dir.mkdir(parents=True, exist_ok=True)
    out_path = pred_dir / "ranking.parquet"
    out_df.to_parquet(out_path, index=False)

    logger.info(
        "Batch scored %d/%d establishments for %s -> %s",
        len(out_df),
        pool_size,
        date,
        out_path,
    )
    return {
        "date": date,
        "k": int(k),
        "explore": float(explore),
        "pool_size": int(pool_size),
        "returned": int(len(out_df)),
        "model_version": str(predictor.metadata["model_version"]),
        "output_path": str(out_path),
    }
