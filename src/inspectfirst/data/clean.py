"""Cleaning, deduplication, and normalization for Chicago food inspection data."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

import pandas as pd

from inspectfirst.config import BBoxConfig
from inspectfirst.logs import get_logger

logger = get_logger(__name__)

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(value: Any) -> str | None:
    """Normalize text by stripping, casefolding, and collapsing internal whitespace."""
    if value is None or pd.isna(value):
        return None
    text = str(value).strip().casefold()
    if not text:
        return None
    return _WHITESPACE_RE.sub(" ", text)


def normalize_zip(value: Any) -> str | None:
    """Normalize ZIP code values such as '60601.0' or '60601-1234' to clean strings."""
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "<na>"}:
        return None
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    return text


def serialize_location(value: Any) -> str | None:
    """Convert Socrata GeoJSON/point dict values into stable JSON strings for Parquet."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True)
    return str(value)


def clean_inspections(
    raw_df: pd.DataFrame,
    bbox: BBoxConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Deduplicate, type-cast, normalize, and flag quirks in raw inspection rows.

    Returns the cleaned DataFrame and a summary statistics dictionary.
    """
    raw_count = len(raw_df)
    if raw_df.empty:
        return raw_df.copy(), {
            "raw_rows": 0,
            "deduped_rows": 0,
            "duplicates_removed": 0,
            "missing_or_zero_license_rows": 0,
            "dup_license_date_type_rows": 0,
            "outside_bbox_rows": 0,
        }

    df = raw_df.copy()

    expected_cols = [
        "inspection_id",
        "dba_name",
        "aka_name",
        "license_",
        "facility_type",
        "risk",
        "address",
        "city",
        "state",
        "zip",
        "inspection_date",
        "inspection_type",
        "results",
        "violations",
        "latitude",
        "longitude",
        "location",
        "community_area",
    ]
    for col in expected_cols:
        if col not in df.columns:
            df[col] = pd.NA

    df["inspection_id"] = pd.to_numeric(df["inspection_id"], errors="coerce").astype("Int64")
    df["license_"] = pd.to_numeric(df["license_"], errors="coerce").astype("Int64")
    df["community_area"] = pd.to_numeric(df["community_area"], errors="coerce").astype("Int64")
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce").astype("float64")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce").astype("float64")
    df["inspection_date"] = pd.to_datetime(df["inspection_date"], errors="coerce", utc=False)
    if getattr(df["inspection_date"].dt, "tz", None) is not None:
        df["inspection_date"] = df["inspection_date"].dt.tz_localize(None)

    text_cols = [
        "dba_name",
        "aka_name",
        "facility_type",
        "risk",
        "address",
        "city",
        "state",
        "inspection_type",
        "results",
        "violations",
    ]
    for col in text_cols:
        df[col] = df[col].map(lambda x: str(x).strip() if pd.notna(x) and str(x).strip() else None)

    df["zip"] = df["zip"].map(normalize_zip)
    df["location"] = df["location"].map(serialize_location)

    # Deduplicate on inspection_id (latest row wins if _pulled_at is present)
    if "_pulled_at" in df.columns:
        df = df.sort_values(["inspection_id", "_pulled_at"], kind="mergesort", na_position="first")
    before_dedup = len(df)
    valid_id_mask = df["inspection_id"].notna()
    deduped_valid = df.loc[valid_id_mask].drop_duplicates(subset=["inspection_id"], keep="last")
    missing_id_rows = df.loc[~valid_id_mask]
    df = pd.concat([deduped_valid, missing_id_rows], ignore_index=True)
    duplicates_removed = before_dedup - len(df)

    # Normalized helper columns
    df["inspection_type_norm"] = df["inspection_type"].map(normalize_text)
    df["facility_type_norm"] = df["facility_type"].map(normalize_text)
    df["city_norm"] = df["city"].map(normalize_text)

    # Quirk flags
    df["is_missing_or_zero_license"] = df["license_"].isna() | (df["license_"] <= 0)

    positive_license = ~df["is_missing_or_zero_license"] & df["inspection_date"].notna()
    dup_mask = pd.Series(False, index=df.index)
    if positive_license.any():
        dup_mask.loc[positive_license] = df.loc[positive_license].duplicated(
            subset=["license_", "inspection_date", "inspection_type_norm"],
            keep=False,
        )
    df["is_dup_license_date_type"] = dup_mask

    if bbox is not None:
        has_coords = df["latitude"].notna() & df["longitude"].notna()
        in_lat = df["latitude"].between(bbox.lat[0], bbox.lat[1])
        in_lon = df["longitude"].between(bbox.lon[0], bbox.lon[1])
        df["is_outside_bbox"] = has_coords & ~(in_lat & in_lon)
    else:
        df["is_outside_bbox"] = False

    stats = {
        "raw_rows": int(raw_count),
        "deduped_rows": int(len(df)),
        "duplicates_removed": int(duplicates_removed),
        "missing_or_zero_license_rows": int(df["is_missing_or_zero_license"].sum()),
        "dup_license_date_type_rows": int(df["is_dup_license_date_type"].sum()),
        "outside_bbox_rows": int(df["is_outside_bbox"].sum()),
    }
    return df, stats


def compute_snapshot_hash(df: pd.DataFrame) -> str:
    """Compute SHA-256 over sorted key columns of the processed inspections table."""
    cols = ["inspection_id", "inspection_date", "results", "inspection_type", "license_"]
    if df.empty:
        return hashlib.sha256(b"empty").hexdigest()

    subset = df[cols].copy()
    subset["inspection_id"] = subset["inspection_id"].astype("Int64").astype("string").fillna("")
    subset["inspection_date"] = (
        pd.to_datetime(subset["inspection_date"]).dt.strftime("%Y-%m-%dT%H:%M:%S").fillna("")
    )
    subset["results"] = subset["results"].astype("string").fillna("")
    subset["inspection_type"] = subset["inspection_type"].astype("string").fillna("")
    subset["license_"] = subset["license_"].astype("Int64").astype("string").fillna("")
    subset = subset.sort_values(cols, kind="mergesort").reset_index(drop=True)

    hasher = hashlib.sha256()
    for row in subset.itertuples(index=False, name=None):
        line = "|".join("" if pd.isna(v) else str(v) for v in row) + "\n"
        hasher.update(line.encode("utf-8"))
    return hasher.hexdigest()
