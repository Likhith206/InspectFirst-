"""Candidate establishment pool selection, ranking, exploration, and feature parity."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from inspectfirst.config import PoolConfig, Settings
from inspectfirst.features.build import build_features, register_history_table
from inspectfirst.models.predictor import ChampionPredictor
from inspectfirst.serve.reasons import build_reasons_batch


def _prepare_pool_frame(history: pd.DataFrame) -> pd.DataFrame:
    """Project and normalize inspection columns required for candidate pool filtering."""
    slim = pd.DataFrame(
        {
            "inspection_id": pd.to_numeric(history["inspection_id"], errors="coerce")
            .fillna(0)
            .astype("int64"),
            "license_": pd.to_numeric(history["license_"], errors="coerce")
            .fillna(-1)
            .astype("int64"),
            "insp_dt": pd.to_datetime(history["inspection_date"], errors="coerce"),
            "inspection_type_norm": history["inspection_type_norm"].astype("object"),
            "results": history["results"]
            .where(pd.notna(history["results"]), None)
            .astype("object"),
            "dba_name": history["dba_name"]
            .where(pd.notna(history["dba_name"]), None)
            .astype("object"),
            "address": history["address"]
            .where(pd.notna(history["address"]), None)
            .astype("object"),
            "zip": history["zip"].where(pd.notna(history["zip"]), None).astype("object"),
            "facility_type": history["facility_type"]
            .where(pd.notna(history["facility_type"]), None)
            .astype("object"),
            "risk": history["risk"].where(pd.notna(history["risk"]), None).astype("object"),
        }
    )
    return slim.loc[(slim["license_"] > 0) & slim["insp_dt"].notna()]


def register_serving_tables(con: duckdb.DuckDBPyConnection, history: pd.DataFrame) -> None:
    """Materialize `history_tbl` and `insp_tbl` once in DuckDB for sub-second serving."""
    register_history_table(con, history)
    slim = _prepare_pool_frame(history)
    con.register("_slim_insp_df", slim)
    con.execute(
        """
        CREATE OR REPLACE TABLE insp_tbl AS
        SELECT
            inspection_id,
            license_,
            CAST(insp_dt AS DATE) AS insp_dt,
            inspection_type_norm,
            results,
            dba_name,
            address,
            zip,
            facility_type,
            risk
        FROM _slim_insp_df
        """
    )
    con.unregister("_slim_insp_df")


def get_candidate_pool(
    history: pd.DataFrame,
    as_of_date: str,
    pool_cfg: PoolConfig,
    routine_type: str = "canvass",
    *,
    con: duckdb.DuckDBPyConnection | None = None,
) -> pd.DataFrame:
    """Return eligible establishments for `as_of_date` with their latest metadata.

    Eligibility criteria (all strictly using records with inspection_date < as_of_date):
      - license_ > 0
      - latest inspection within `max_years_since_last` years of `as_of_date`
      - latest result not in `exclude_latest_results`
      - no routine (`canvass`) inspection within `min_days_since_routine` days
    """
    if history.empty:
        return pd.DataFrame(
            columns=["license_", "dba_name", "address", "zip", "facility_type", "risk"]
        )

    own_con = con is None
    db = duckdb.connect(database=":memory:") if own_con else con
    assert db is not None
    try:
        if own_con:
            db.register("insp_tbl", _prepare_pool_frame(history))

        excluded_list = list(pool_cfg.exclude_latest_results) or ["__none__"]
        placeholders = ",".join("?" for _ in excluded_list)
        max_days_last = int(pool_cfg.max_years_since_last * 365)

        sql = f"""
        WITH per_lic AS (
            SELECT
                license_,
                MAX(CAST(insp_dt AS DATE)) AS latest_dt,
                MAX(
                    CASE
                        WHEN inspection_type_norm = ? THEN CAST(insp_dt AS DATE)
                    END
                ) AS latest_routine_dt,
                ARG_MAX(
                    results,
                    STRUCT_PACK(dt := CAST(insp_dt AS DATE), id := inspection_id)
                ) AS latest_result,
                ARG_MAX(
                    dba_name,
                    STRUCT_PACK(dt := CAST(insp_dt AS DATE), id := inspection_id)
                ) AS dba_name,
                ARG_MAX(
                    address,
                    STRUCT_PACK(dt := CAST(insp_dt AS DATE), id := inspection_id)
                ) AS address,
                ARG_MAX(
                    zip,
                    STRUCT_PACK(dt := CAST(insp_dt AS DATE), id := inspection_id)
                ) AS zip,
                ARG_MAX(
                    facility_type,
                    STRUCT_PACK(dt := CAST(insp_dt AS DATE), id := inspection_id)
                ) AS facility_type,
                ARG_MAX(
                    risk,
                    STRUCT_PACK(dt := CAST(insp_dt AS DATE), id := inspection_id)
                ) AS risk
            FROM insp_tbl
            WHERE CAST(insp_dt AS DATE) < CAST(? AS DATE)
            GROUP BY license_
        )
        SELECT
            license_,
            dba_name,
            address,
            zip,
            facility_type,
            risk
        FROM per_lic
        WHERE DATEDIFF('day', latest_dt, CAST(? AS DATE)) <= ?
          AND COALESCE(latest_result, '') NOT IN ({placeholders})
          AND (
              latest_routine_dt IS NULL
              OR DATEDIFF('day', latest_routine_dt, CAST(? AS DATE)) >= ?
          )
        ORDER BY license_
        """
        params: list[Any] = [
            routine_type,
            as_of_date,
            as_of_date,
            max_days_last,
            *excluded_list,
            as_of_date,
            int(pool_cfg.min_days_since_routine),
        ]
        return db.execute(sql, params).df()
    finally:
        if own_con:
            db.close()


def get_establishment_metadata(
    history: pd.DataFrame,
    license_id: int,
    as_of_date: str,
) -> dict[str, Any] | None:
    """Fetch latest metadata strictly before `as_of_date` for a single license, or None."""
    as_of_ts = pd.Timestamp(as_of_date)
    sub = history.loc[
        (history["license_"] == license_id)
        & (pd.to_datetime(history["inspection_date"]) < as_of_ts)
    ]
    if sub.empty:
        return None
    latest = sub.sort_values(["inspection_date", "inspection_id"]).iloc[-1]
    return {
        "license": int(license_id),
        "dba_name": None if pd.isna(latest["dba_name"]) else str(latest["dba_name"]),
        "address": None if pd.isna(latest["address"]) else str(latest["address"]),
        "zip": None if pd.isna(latest["zip"]) else str(latest["zip"]),
        "facility_type": None if pd.isna(latest["facility_type"]) else str(latest["facility_type"]),
        "risk": None if pd.isna(latest["risk"]) else str(latest["risk"]),
    }


def rank_pool(
    history: pd.DataFrame,
    predictor: ChampionPredictor,
    cfg: Settings,
    as_of_date: str,
    k: int,
    explore: float,
    *,
    con: duckdb.DuckDBPyConnection | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Build candidate pool, compute features, score, sample exploration, and explain."""
    pool_df = get_candidate_pool(
        history,
        as_of_date=as_of_date,
        pool_cfg=cfg.pool,
        routine_type=cfg.labels.routine_type,
        con=con,
    )
    pool_size = len(pool_df)
    if pool_size == 0:
        return [], 0

    requests = pd.DataFrame(
        {
            "license_": pool_df["license_"].astype("int64").values,
            "as_of_date": [as_of_date] * pool_size,
        }
    )
    features_df = build_features(history, requests, predictor.feature_cfg, con=con)
    scores = predictor.predict_proba(features_df)

    scored = pool_df.copy()
    scored["score"] = scores
    scored["_feat_idx"] = np.arange(pool_size)

    # Sort deterministically: highest score first, ties broken by license_ ascending
    scored = scored.sort_values(
        ["score", "license_"], ascending=[False, True], kind="mergesort"
    ).reset_index(drop=True)

    actual_k = min(int(k), pool_size)
    n_explore = min(actual_k, int(round(actual_k * float(explore))))
    n_model = actual_k - n_explore

    model_rows = scored.iloc[:n_model].copy()
    model_rows["selection"] = "model"

    if n_explore > 0 and n_model < pool_size:
        remainder = scored.iloc[n_model:]
        seed_int = int(as_of_date.replace("-", ""))
        rng = np.random.default_rng(seed_int)
        chosen_pos = rng.choice(len(remainder), size=min(n_explore, len(remainder)), replace=False)
        explore_rows = remainder.iloc[np.sort(chosen_pos)].copy()
        explore_rows["selection"] = "exploration"
        selected = pd.concat([model_rows, explore_rows], ignore_index=True)
    else:
        selected = model_rows.reset_index(drop=True)

    selected["rank"] = np.arange(1, len(selected) + 1)

    # Compute LightGBM contributions ONLY for returned rows to keep latency < 2s
    selected_features = features_df.iloc[selected["_feat_idx"].to_numpy()].reset_index(drop=True)
    contribs = predictor.predict_contribs(selected_features)
    reasons_list = build_reasons_batch(selected_features, contribs, top_n=3)

    items: list[dict[str, Any]] = []
    for idx, row in enumerate(selected.itertuples(index=False)):
        items.append(
            {
                "license": int(row.license_),
                "dba_name": None if pd.isna(row.dba_name) else str(row.dba_name),
                "address": None if pd.isna(row.address) else str(row.address),
                "zip": None if pd.isna(row.zip) else str(row.zip),
                "facility_type": None if pd.isna(row.facility_type) else str(row.facility_type),
                "risk": None if pd.isna(row.risk) else str(row.risk),
                "score": round(float(row.score), 6),
                "rank": int(row.rank),
                "selection": str(row.selection),
                "reasons": reasons_list[idx],
            }
        )
    return items, pool_size


def score_single_establishment(
    history: pd.DataFrame,
    predictor: ChampionPredictor,
    license_id: int,
    as_of_date: str,
    *,
    con: duckdb.DuckDBPyConnection | None = None,
) -> dict[str, Any] | None:
    """Score a single establishment as of `as_of_date`; return None if unknown/no history."""
    meta = get_establishment_metadata(history, license_id, as_of_date)
    if meta is None:
        return None

    req = pd.DataFrame({"license_": [int(license_id)], "as_of_date": [as_of_date]})
    feat_df = build_features(history, req, predictor.feature_cfg, con=con)
    prob = float(predictor.predict_proba(feat_df)[0])
    contribs = predictor.predict_contribs(feat_df)
    reasons = build_reasons_batch(feat_df, contribs, top_n=3)[0]

    return {
        **meta,
        "date": as_of_date,
        "score": round(prob, 6),
        "reasons": reasons,
        "model_version": str(predictor.metadata["model_version"]),
    }


class RankLRUCache:
    """Bounded LRU cache keyed by (date, k, explore)."""

    def __init__(self, maxsize: int = 64) -> None:
        self.maxsize = max(1, int(maxsize))
        self._store: OrderedDict[tuple[str, int, float], tuple[list[dict[str, Any]], int]] = (
            OrderedDict()
        )

    def get(self, key: tuple[str, int, float]) -> tuple[list[dict[str, Any]], int] | None:
        val = self._store.get(key)
        if val is not None:
            self._store.move_to_end(key)
        return val

    def put(self, key: tuple[str, int, float], value: tuple[list[dict[str, Any]], int]) -> None:
        self._store[key] = value
        self._store.move_to_end(key)
        while len(self._store) > self.maxsize:
            self._store.popitem(last=False)
