"""Full and incremental ingestion pipeline for Chicago Food Inspections."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd

from inspectfirst.config import Settings
from inspectfirst.data.clean import clean_inspections, compute_snapshot_hash, serialize_location
from inspectfirst.data.socrata import SocrataClient
from inspectfirst.data.validate import validate_dataframe
from inspectfirst.logs import get_logger

logger = get_logger(__name__)


def _refresh_dup_license_date_type(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute the same-(license_, inspection_date, inspection_type_norm) flag."""
    out = df.copy()
    positive = (~out["is_missing_or_zero_license"]) & out["inspection_date"].notna()
    dup_mask = pd.Series(False, index=out.index)
    if positive.any():
        dup_mask.loc[positive] = out.loc[positive].duplicated(
            subset=["license_", "inspection_date", "inspection_type_norm"],
            keep=False,
        )
    out["is_dup_license_date_type"] = dup_mask
    return out


def run_ingest(
    cfg: Settings,
    *,
    full: bool = False,
    trailing_days: int | None = None,
    client: SocrataClient | None = None,
) -> dict[str, Any]:
    """Pull records from Socrata, write immutable raw Parquet, clean, validate, and upsert."""
    socrata = client or SocrataClient(cfg.socrata)
    now_utc = datetime.now(UTC)
    pull_date = now_utc.strftime("%Y-%m-%d")
    pulled_at_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

    logger.info("Asserting upstream Socrata schema for dataset %s", cfg.socrata.dataset_id)
    field_names, has_community_area = socrata.assert_schema()

    val_dir = cfg.paths.reports_dir / "validation"
    val_dir.mkdir(parents=True, exist_ok=True)
    probe_path = val_dir / "system_fields_probe.json"
    if full or not probe_path.exists():
        probe = socrata.probe_system_fields()
        with probe_path.open("w", encoding="utf-8") as fh:
            json.dump(probe, fh, indent=2)
        logger.info(
            "Probed system fields: has_created_at=%s, created_at_varies=%s (distinct=%d)",
            probe["has_created_at"],
            probe["created_at_varies"],
            probe["distinct_created_at"],
        )

    days = trailing_days if trailing_days is not None else cfg.ingest.trailing_days
    where_clause: str | None = None
    if not full:
        cutoff = (now_utc - timedelta(days=days)).strftime("%Y-%m-%dT00:00:00")
        where_clause = f"inspection_date >= '{cutoff}'"

    api_count = socrata.fetch_count(where=where_clause)
    logger.info("API $select=count(*) at pull time: %d (full=%s)", api_count, full)

    raw_df = socrata.fetch_rows(
        where=where_clause,
        include_community_area=has_community_area,
        include_system_created_at=False,
    )
    raw_rows = len(raw_df)
    if raw_rows != api_count:
        logger.warning(
            "Row count mismatch between API count (%d) and fetched rows (%d).",
            api_count,
            raw_rows,
        )

    raw_to_save = raw_df.copy()
    if "location" in raw_to_save.columns:
        raw_to_save["location"] = raw_to_save["location"].map(serialize_location)
    raw_to_save["_pulled_at"] = pulled_at_iso

    raw_dir = cfg.paths.data_dir / "raw" / f"pull_date={pull_date}"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / "part-0000.parquet"
    raw_to_save.to_parquet(raw_path, index=False)
    logger.info("Saved raw pull (%d rows) to %s", raw_rows, raw_path)

    cleaned_batch, clean_stats = clean_inspections(raw_to_save, bbox=cfg.validation.chicago_bbox)
    valid_batch, rejected_batch, val_result = validate_dataframe(
        cleaned_batch,
        cfg,
        pull_date=pull_date,
        clean_first=False,
        check_trailing_min_rows=not full,
        write_outputs=True,
    )

    processed_dir = cfg.paths.data_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    processed_path = processed_dir / "inspections.parquet"

    if processed_path.exists():
        existing = pd.read_parquet(processed_path)
        first_seen_map = dict(
            zip(
                existing["inspection_id"].tolist(),
                existing["first_seen_at"].tolist(),
                strict=False,
            )
        )
    else:
        existing = pd.DataFrame()
        first_seen_map = {}

    valid_batch = valid_batch.copy()
    valid_batch["first_seen_at"] = [
        first_seen_map.get(iid, pulled_at_iso) for iid in valid_batch["inspection_id"].tolist()
    ]

    if full or existing.empty:
        merged = valid_batch
    else:
        incoming_ids = set(valid_batch["inspection_id"].dropna().tolist())
        kept_existing = existing.loc[~existing["inspection_id"].isin(incoming_ids)]
        merged = pd.concat([kept_existing, valid_batch], ignore_index=True)

    merged = _refresh_dup_license_date_type(merged)
    merged = merged.sort_values("inspection_id", kind="mergesort").reset_index(drop=True)
    merged.to_parquet(processed_path, index=False)

    snapshot_hash = compute_snapshot_hash(merged)
    data_max_date = (
        pd.to_datetime(merged["inspection_date"]).max().strftime("%Y-%m-%d")
        if not merged.empty
        else None
    )

    manifest: dict[str, Any] = {
        "pull_date": pull_date,
        "pulled_at_utc": pulled_at_iso,
        "mode": "full" if full else f"incremental_{days}d",
        "api_count": int(api_count),
        "raw_rows": int(raw_rows),
        "duplicates_removed": int(clean_stats["duplicates_removed"]),
        "quarantined_rows": int(len(rejected_batch)),
        "batch_valid_rows": int(len(valid_batch)),
        "processed_rows": int(len(merged)),
        "raw_minus_duplicates": int(raw_rows - clean_stats["duplicates_removed"]),
        "missing_or_zero_license_rows": int(merged["is_missing_or_zero_license"].sum()),
        "dup_license_date_type_rows": int(merged["is_dup_license_date_type"].sum()),
        "outside_bbox_rows": int(merged["is_outside_bbox"].sum()),
        "snapshot_hash": snapshot_hash,
        "data_max_date": data_max_date,
        "schema_columns_count": len(field_names),
        "has_community_area": has_community_area,
        "validation_passed": val_result.passed,
        "raw_path": str(raw_path),
        "processed_path": str(processed_path),
    }

    manifest_path = val_dir / "latest_ingest.json"
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    if not val_result.passed:
        raise RuntimeError(
            f"Validation failed after ingest (quarantine_rate={val_result.quarantine_rate:.4f})."
        )

    logger.info(
        "Ingest complete: processed=%d, snapshot_hash=%s, data_max_date=%s",
        len(merged),
        snapshot_hash[:12],
        data_max_date,
    )
    return manifest
