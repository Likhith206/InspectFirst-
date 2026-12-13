"""Point-in-time feature builder shared across training, evaluation, monitoring, and serving."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from inspectfirst.config import Settings
from inspectfirst.data.clean import normalize_text
from inspectfirst.logs import get_logger

logger = get_logger(__name__)

LAST_RESULT_LEVELS: tuple[str, ...] = ("pass", "conditions", "fail", "other")

FEATURES: dict[str, str] = {
    "days_since_last_inspection": "float64",
    "days_since_last_routine": "float64",
    "last_result": "category",
    "prior_inspections": "int64",
    "prior_routine": "int64",
    "prior_fails": "int64",
    "prior_fail_rate_smoothed": "float64",
    "days_since_last_fail": "float64",
    "fails_365d": "int64",
    "complaints_365d": "int64",
    "reinspections_365d": "int64",
    "violations_last": "float64",
    "risk_level": "int64",
    "facility_group": "category",
    "establishment_age_days": "float64",
    "month": "int64",
    "day_of_week": "int64",
}

FEATURE_NAMES: tuple[str, ...] = tuple(FEATURES.keys())


@dataclass(frozen=True)
class FeatureConfig:
    """Parameters and training-derived levels required for deterministic feature construction."""

    smoothing_m: int = 5
    top_facility_groups: int = 12
    window_days: int = 365
    routine_type: str = "canvass"
    base_fail_rate: float = 0.22
    facility_levels: tuple[str, ...] = ("other",)


@dataclass(frozen=True)
class SplitWindows:
    """Non-overlapping calendar date windows for train, validation, and test."""

    data_max_date: str
    data_end: str
    train_start: str
    train_end: str
    valid_start: str
    valid_end: str
    test_start: str
    test_end: str


def _prepare_history(history: pd.DataFrame) -> pd.DataFrame:
    """Select and type-normalize the history columns needed by DuckDB."""
    if history.empty:
        return pd.DataFrame(
            {
                "inspection_id": pd.Series(dtype="int64"),
                "license_": pd.Series(dtype="int64"),
                "inspection_date": pd.Series(dtype="datetime64[ns]"),
                "inspection_type_norm": pd.Series(dtype="object"),
                "facility_type_norm": pd.Series(dtype="object"),
                "results": pd.Series(dtype="object"),
                "violations": pd.Series(dtype="object"),
                "risk": pd.Series(dtype="object"),
            }
        )

    h = pd.DataFrame()
    if "inspection_id" in history.columns:
        h["inspection_id"] = (
            pd.to_numeric(history["inspection_id"], errors="coerce").fillna(0).astype("int64")
        )
    else:
        h["inspection_id"] = pd.RangeIndex(start=1, stop=len(history) + 1, dtype="int64")

    h["license_"] = pd.to_numeric(history["license_"], errors="coerce").fillna(-1).astype("int64")
    h["inspection_date"] = pd.to_datetime(history["inspection_date"], errors="coerce")
    if getattr(h["inspection_date"].dt, "tz", None) is not None:
        h["inspection_date"] = h["inspection_date"].dt.tz_localize(None)

    if "inspection_type_norm" in history.columns:
        h["inspection_type_norm"] = history["inspection_type_norm"].astype("object")
    elif "inspection_type" in history.columns:
        h["inspection_type_norm"] = history["inspection_type"].map(normalize_text)
    else:
        h["inspection_type_norm"] = None

    if "facility_type_norm" in history.columns:
        h["facility_type_norm"] = history["facility_type_norm"].astype("object")
    elif "facility_type" in history.columns:
        h["facility_type_norm"] = history["facility_type"].map(normalize_text)
    else:
        h["facility_type_norm"] = None

    for col in ("results", "violations", "risk"):
        if col in history.columns:
            h[col] = history[col].where(pd.notna(history[col]), None).astype("object")
        else:
            h[col] = None

    return h.loc[(h["license_"] > 0) & h["inspection_date"].notna()].reset_index(drop=True)


def register_history_table(con: duckdb.DuckDBPyConnection, history: pd.DataFrame) -> None:
    """Materialize a pre-parsed DuckDB `history_tbl` for fast repeated serving queries."""
    hist_df = _prepare_history(history)
    con.register("_raw_hist_df", hist_df)
    con.execute(
        """
        CREATE OR REPLACE TABLE history_tbl AS
        SELECT
            inspection_id,
            license_,
            CAST(inspection_date AS DATE) AS inspection_date,
            inspection_type_norm,
            facility_type_norm,
            results,
            violations,
            risk
        FROM _raw_hist_df
        """
    )
    con.unregister("_raw_hist_df")


def build_features(
    history: pd.DataFrame,
    requests: pd.DataFrame,
    cfg: FeatureConfig,
    *,
    con: duckdb.DuckDBPyConnection | None = None,
) -> pd.DataFrame:
    """Compute point-in-time features for `requests` (`[license_, as_of_date]`).

    Every feature uses only history rows with `inspection_date < as_of_date` (strict).
    """
    if not {"license_", "as_of_date"}.issubset(requests.columns):
        raise ValueError("requests DataFrame must contain columns ['license_', 'as_of_date']")

    if requests.empty:
        empty = pd.DataFrame(columns=list(FEATURE_NAMES))
        return _apply_feature_dtypes(empty, cfg)

    req_df = pd.DataFrame(
        {
            "_req_idx": pd.RangeIndex(len(requests), dtype="int64"),
            "license_": pd.to_numeric(requests["license_"], errors="coerce")
            .fillna(-1)
            .astype("int64"),
            "as_of_date": pd.to_datetime(requests["as_of_date"], errors="coerce"),
        }
    )
    if getattr(req_df["as_of_date"].dt, "tz", None) is not None:
        req_df["as_of_date"] = req_df["as_of_date"].dt.tz_localize(None)

    own_con = con is None
    db = duckdb.connect(database=":memory:") if own_con else con
    assert db is not None
    try:
        if own_con:
            hist_df = _prepare_history(history)
            db.register("history_tbl", hist_df)
        db.register("requests_tbl", req_df)

        sql = """
        WITH req AS (
            SELECT
                _req_idx,
                license_,
                CAST(as_of_date AS DATE) AS as_of_dt
            FROM requests_tbl
        ),
        hist AS (
            SELECT
                inspection_id,
                license_,
                CAST(inspection_date AS DATE) AS insp_dt,
                inspection_type_norm,
                facility_type_norm,
                results,
                risk,
                CASE
                    WHEN violations IS NOT NULL AND LENGTH(TRIM(violations)) > 0
                    THEN CAST(ARRAY_LENGTH(STRING_SPLIT(TRIM(violations), ' | ')) AS DOUBLE)
                    ELSE NULL
                END AS violation_items
            FROM history_tbl
        ),
        agg AS (
            SELECT
                r._req_idx,
                r.as_of_dt,
                MAX(h.insp_dt) AS last_insp_dt,
                MIN(h.insp_dt) AS first_insp_dt,
                MAX(CASE WHEN h.inspection_type_norm = ? THEN h.insp_dt END) AS last_routine_dt,
                MAX(CASE WHEN h.results = 'Fail' THEN h.insp_dt END) AS last_fail_dt,
                ARG_MAX(
                    CASE
                        WHEN h.results IN ('Fail', 'Pass', 'Pass w/ Conditions') THEN h.results
                    END,
                    CASE
                        WHEN h.results IN ('Fail', 'Pass', 'Pass w/ Conditions')
                        THEN STRUCT_PACK(dt := h.insp_dt, id := h.inspection_id)
                    END
                ) AS last_outcome_raw,
                ARG_MAX(
                    h.risk,
                    STRUCT_PACK(dt := h.insp_dt, id := h.inspection_id)
                ) AS last_risk_raw,
                ARG_MAX(
                    h.facility_type_norm,
                    STRUCT_PACK(dt := h.insp_dt, id := h.inspection_id)
                ) AS last_facility_raw,
                ARG_MAX(
                    h.violation_items,
                    CASE
                        WHEN h.violation_items IS NOT NULL
                        THEN STRUCT_PACK(dt := h.insp_dt, id := h.inspection_id)
                    END
                ) AS violations_last,
                COUNT(h.inspection_id) AS prior_inspections,
                COALESCE(SUM(CASE WHEN h.inspection_type_norm = ? THEN 1 ELSE 0 END), 0)
                    AS prior_routine,
                COALESCE(SUM(CASE WHEN h.results = 'Fail' THEN 1 ELSE 0 END), 0) AS prior_fails,
                COALESCE(
                    SUM(
                        CASE
                            WHEN h.results IN ('Fail', 'Pass', 'Pass w/ Conditions')
                            THEN 1 ELSE 0
                        END
                    ),
                    0
                ) AS prior_outcomes,
                COALESCE(
                    SUM(
                        CASE
                            WHEN h.results = 'Fail'
                             AND h.insp_dt >= r.as_of_dt - CAST(? AS INTEGER) * INTERVAL 1 DAY
                            THEN 1 ELSE 0
                        END
                    ),
                    0
                ) AS fails_365d,
                COALESCE(
                    SUM(
                        CASE
                            WHEN (
                                CONTAINS(COALESCE(h.inspection_type_norm, ''), 'complaint')
                                OR CONTAINS(
                                    COALESCE(h.inspection_type_norm, ''),
                                    'suspected food poisoning'
                                )
                            )
                             AND h.insp_dt >= r.as_of_dt - CAST(? AS INTEGER) * INTERVAL 1 DAY
                            THEN 1 ELSE 0
                        END
                    ),
                    0
                ) AS complaints_365d,
                COALESCE(
                    SUM(
                        CASE
                            WHEN CONTAINS(COALESCE(h.inspection_type_norm, ''), 're-inspection')
                             AND h.insp_dt >= r.as_of_dt - CAST(? AS INTEGER) * INTERVAL 1 DAY
                            THEN 1 ELSE 0
                        END
                    ),
                    0
                ) AS reinspections_365d
            FROM req r
            LEFT JOIN hist h
              ON h.license_ = r.license_
             AND h.insp_dt <= r.as_of_dt
            GROUP BY r._req_idx, r.as_of_dt
        )
        SELECT
            CAST(DATEDIFF('day', last_insp_dt, as_of_dt) AS DOUBLE) AS days_since_last_inspection,
            CAST(DATEDIFF('day', last_routine_dt, as_of_dt) AS DOUBLE) AS days_since_last_routine,
            CASE last_outcome_raw
                WHEN 'Pass' THEN 'pass'
                WHEN 'Pass w/ Conditions' THEN 'conditions'
                WHEN 'Fail' THEN 'fail'
                ELSE 'other'
            END AS last_result,
            CAST(prior_inspections AS BIGINT) AS prior_inspections,
            CAST(prior_routine AS BIGINT) AS prior_routine,
            CAST(prior_fails AS BIGINT) AS prior_fails,
            CAST(
                (CAST(prior_fails AS DOUBLE) + CAST(? AS DOUBLE) * CAST(? AS DOUBLE))
                / (CAST(prior_outcomes AS DOUBLE) + CAST(? AS DOUBLE))
                AS DOUBLE
            ) AS prior_fail_rate_smoothed,
            CAST(DATEDIFF('day', last_fail_dt, as_of_dt) AS DOUBLE) AS days_since_last_fail,
            CAST(fails_365d AS BIGINT) AS fails_365d,
            CAST(complaints_365d AS BIGINT) AS complaints_365d,
            CAST(reinspections_365d AS BIGINT) AS reinspections_365d,
            CAST(violations_last AS DOUBLE) AS violations_last,
            CASE last_risk_raw
                WHEN 'Risk 1 (High)' THEN 1
                WHEN 'Risk 2 (Medium)' THEN 2
                WHEN 'Risk 3 (Low)' THEN 3
                ELSE 0
            END AS risk_level,
            last_facility_raw AS _facility_raw,
            CAST(DATEDIFF('day', first_insp_dt, as_of_dt) AS DOUBLE) AS establishment_age_days,
            CAST(MONTH(as_of_dt) AS BIGINT) AS month,
            CAST(ISODOW(as_of_dt) - 1 AS BIGINT) AS day_of_week
        FROM agg
        ORDER BY _req_idx
        """

        params = [
            cfg.routine_type,
            cfg.routine_type,
            int(cfg.window_days),
            int(cfg.window_days),
            int(cfg.window_days),
            float(cfg.smoothing_m),
            float(cfg.base_fail_rate),
            float(cfg.smoothing_m),
        ]
        out = db.execute(sql, params).df()
    finally:
        if own_con:
            db.close()
        else:
            db.unregister("requests_tbl")

    allowed_facilities = set(cfg.facility_levels) - {"other"}
    out["facility_group"] = out.pop("_facility_raw").map(
        lambda val: val if isinstance(val, str) and val in allowed_facilities else "other"
    )
    out = out[list(FEATURE_NAMES)]
    return _apply_feature_dtypes(out, cfg)


def _apply_feature_dtypes(df: pd.DataFrame, cfg: FeatureConfig) -> pd.DataFrame:
    """Enforce exact column order and pandas dtypes including fixed category levels."""
    out = df.copy()
    facility_levels = list(dict.fromkeys([*cfg.facility_levels, "other"]))
    for col, dtype in FEATURES.items():
        if col == "last_result":
            out[col] = pd.Categorical(
                out[col].where(out[col].isin(LAST_RESULT_LEVELS), "other"),
                categories=list(LAST_RESULT_LEVELS),
                ordered=False,
            )
        elif col == "facility_group":
            out[col] = pd.Categorical(
                out[col].where(out[col].isin(facility_levels), "other"),
                categories=facility_levels,
                ordered=False,
            )
        elif dtype == "int64":
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).astype("int64")
        else:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    return out[list(FEATURE_NAMES)]


def compute_time_splits(data_max_date: pd.Timestamp, cfg: Settings) -> SplitWindows:
    """Compute non-overlapping calendar train, validation, and test date boundaries."""
    max_ts = pd.Timestamp(data_max_date).normalize()
    data_end_ts = max_ts - pd.Timedelta(days=cfg.labels.label_settle_days)

    # Last complete calendar month ending on or before data_end_ts
    month_end = data_end_ts.to_period("M").to_timestamp("M")
    if month_end > data_end_ts:
        last_complete_month = (data_end_ts.to_period("M") - 1).to_timestamp("M")
    else:
        last_complete_month = month_end

    test_end_ts = last_complete_month
    test_start_ts = (test_end_ts.to_period("M") - (cfg.splits.test_months - 1)).to_timestamp("M")
    # Convert period start (MonthEnd - k + 1) to first day of that month
    test_start_ts = test_start_ts.to_period("M").to_timestamp()

    valid_end_ts = test_start_ts - pd.Timedelta(days=1)
    valid_start_ts = (
        valid_end_ts.to_period("M") - (cfg.splits.validation_months - 1)
    ).to_timestamp()

    train_start_ts = pd.Timestamp(cfg.splits.production_train_start).normalize()
    train_end_ts = valid_start_ts - pd.Timedelta(days=1)

    if train_end_ts < train_start_ts:
        raise ValueError(
            f"Invalid splits: train_end ({train_end_ts.date()}) < "
            f"train_start ({train_start_ts.date()})."
        )

    return SplitWindows(
        data_max_date=max_ts.strftime("%Y-%m-%d"),
        data_end=data_end_ts.strftime("%Y-%m-%d"),
        train_start=train_start_ts.strftime("%Y-%m-%d"),
        train_end=train_end_ts.strftime("%Y-%m-%d"),
        valid_start=valid_start_ts.strftime("%Y-%m-%d"),
        valid_end=valid_end_ts.strftime("%Y-%m-%d"),
        test_start=test_start_ts.strftime("%Y-%m-%d"),
        test_end=test_end_ts.strftime("%Y-%m-%d"),
    )


def fit_feature_config(
    train_targets: pd.DataFrame,
    cfg: Settings,
) -> FeatureConfig:
    """Fit training-window base fail rate and top facility groups without peeking at val/test."""
    if train_targets.empty:
        raise ValueError("Cannot fit FeatureConfig on an empty training window.")

    base_fail_rate = float(train_targets["results"].isin(cfg.labels.positive).mean())
    fac_counts = (
        train_targets["facility_type_norm"]
        .dropna()
        .loc[lambda s: s != "other"]
        .value_counts()
        .head(cfg.features.top_facility_groups)
    )
    facility_levels = tuple([str(x) for x in fac_counts.index.tolist()] + ["other"])

    return FeatureConfig(
        smoothing_m=cfg.features.smoothing_m,
        top_facility_groups=cfg.features.top_facility_groups,
        window_days=cfg.features.window_days,
        routine_type=cfg.labels.routine_type,
        base_fail_rate=base_fail_rate,
        facility_levels=facility_levels,
    )


def build_training_dataset(
    cfg: Settings,
    processed_path: Path | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Build point-in-time modelling features with labels and strict time splits."""
    t0 = time.monotonic()
    src_path = processed_path or (cfg.paths.data_dir / "processed" / "inspections.parquet")
    if not src_path.exists():
        raise FileNotFoundError(f"Processed inspections not found at {src_path}")

    df = pd.read_parquet(src_path)
    df["inspection_date"] = pd.to_datetime(df["inspection_date"])
    if getattr(df["inspection_date"].dt, "tz", None) is not None:
        df["inspection_date"] = df["inspection_date"].dt.tz_localize(None)

    windows = compute_time_splits(df["inspection_date"].max(), cfg)
    valid_outcomes = set(cfg.labels.positive) | set(cfg.labels.negative)

    routine_mask = (
        df["license_"].notna()
        & (df["license_"] > 0)
        & (df["inspection_type_norm"] == cfg.labels.routine_type)
        & (df["results"].isin(valid_outcomes))
        & (df["inspection_date"] >= pd.Timestamp(windows.train_start))
        & (df["inspection_date"] <= pd.Timestamp(windows.test_end))
    )
    targets = df.loc[routine_mask].sort_values(["inspection_date", "inspection_id"]).copy()

    # Assign strict time splits
    targets["split"] = "train"
    targets.loc[
        targets["inspection_date"] >= pd.Timestamp(windows.valid_start),
        "split",
    ] = "valid"
    targets.loc[
        targets["inspection_date"] >= pd.Timestamp(windows.test_start),
        "split",
    ] = "test"
    targets["label"] = targets["results"].isin(cfg.labels.positive).astype("int64")

    # Fit base rate and facility levels strictly on the training split
    train_only = targets.loc[targets["split"] == "train"]
    feature_cfg = fit_feature_config(train_only, cfg)

    # Full history (including pre-2018-07 and non-routine records) feeds point-in-time features
    requests = pd.DataFrame(
        {
            "license_": targets["license_"].astype("int64").values,
            "as_of_date": targets["inspection_date"].values,
        }
    )
    feat_df = build_features(df, requests, feature_cfg)

    combined = pd.concat(
        [
            targets[
                [
                    "inspection_id",
                    "license_",
                    "inspection_date",
                    "label",
                    "split",
                    "community_area",
                    "zip",
                ]
            ].reset_index(drop=True),
            feat_df.reset_index(drop=True),
        ],
        axis=1,
    )

    before_drop = len(combined)
    combined = combined.loc[combined["prior_inspections"] > 0].reset_index(drop=True)
    dropped_no_history = int(before_drop - len(combined))

    out_file = output_path or (cfg.paths.data_dir / "features" / "training.parquet")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(out_file, index=False)

    split_counts = {str(k): int(v) for k, v in combined["split"].value_counts().to_dict().items()}
    split_fail_rates = {
        str(s): round(float(combined.loc[combined["split"] == s, "label"].mean()), 6)
        for s in ("train", "valid", "test")
        if (combined["split"] == s).any()
    }
    elapsed_s = round(time.monotonic() - t0, 2)

    meta = {
        "windows": asdict(windows),
        "feature_config": asdict(feature_cfg),
        "features": FEATURES,
        "rows_before_history_filter": int(before_drop),
        "dropped_no_prior_history": dropped_no_history,
        "total_rows": int(len(combined)),
        "split_counts": split_counts,
        "split_fail_rates": split_fail_rates,
        "elapsed_seconds": elapsed_s,
        "output_path": str(out_file),
    }

    meta_file = out_file.parent / "feature_metadata.json"
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    logger.info(
        "Built training features in %.2fs: total=%d, dropped_no_history=%d, splits=%s",
        elapsed_s,
        len(combined),
        dropped_no_history,
        split_counts,
    )
    return meta
