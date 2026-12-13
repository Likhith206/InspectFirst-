"""Unit tests for candidate pool, reason codes, exploration, and batch scoring."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from inspectfirst.config import PoolConfig, Settings
from inspectfirst.features.build import FEATURE_NAMES
from inspectfirst.serve.batch import run_batch_score
from inspectfirst.serve.pool import RankLRUCache, get_candidate_pool
from inspectfirst.serve.reasons import top_reasons_for_row
from tests.fixtures.micro_history import make_micro_history


def test_candidate_pool_filters_recent_routine_and_closed() -> None:
    """Pool excludes recent routine visits (<60d), stale sites (>3y), and Out of Business."""
    hist = make_micro_history().copy()
    # Add license 3003 Out of Business and license 4004 stale (>3 years)
    extra = pd.DataFrame(
        [
            {
                "inspection_id": 301,
                "dba_name": "CLOSED PLACE",
                "aka_name": "CLOSED PLACE",
                "license_": 3003,
                "facility_type": "Restaurant",
                "facility_type_norm": "restaurant",
                "risk": "Risk 1 (High)",
                "address": "300 S WABASH",
                "city": "CHICAGO",
                "city_norm": "chicago",
                "state": "IL",
                "zip": "60604",
                "inspection_date": pd.Timestamp("2024-06-01"),
                "inspection_type": "Canvass",
                "inspection_type_norm": "canvass",
                "results": "Out of Business",
                "violations": None,
                "latitude": 41.878,
                "longitude": -87.626,
                "location": None,
                "community_area": 32,
                "is_missing_or_zero_license": False,
                "is_dup_license_date_type": False,
                "is_outside_bbox": False,
            },
            {
                "inspection_id": 401,
                "dba_name": "OLD PLACE",
                "aka_name": "OLD PLACE",
                "license_": 4004,
                "facility_type": "Restaurant",
                "facility_type_norm": "restaurant",
                "risk": "Risk 2 (Medium)",
                "address": "400 W LAKE",
                "city": "CHICAGO",
                "city_norm": "chicago",
                "state": "IL",
                "zip": "60606",
                "inspection_date": pd.Timestamp("2020-01-01"),
                "inspection_type": "Canvass",
                "inspection_type_norm": "canvass",
                "results": "Pass",
                "violations": None,
                "latitude": 41.885,
                "longitude": -87.638,
                "location": None,
                "community_area": 32,
                "is_missing_or_zero_license": False,
                "is_dup_license_date_type": False,
                "is_outside_bbox": False,
            },
        ]
    )
    full = pd.concat([hist, extra], ignore_index=True)

    # As of 2024-11-15:
    # - 1001 last routine was 2024-06-15 (>60d ago) -> eligible
    # - 2002 last routine was 2024-11-01 (<60d ago) -> excluded
    # - 3003 Out of Business -> excluded
    # - 4004 >3y stale -> excluded
    pool = get_candidate_pool(full, "2024-11-15", PoolConfig())
    assert pool["license_"].tolist() == [1001]


def test_top_reasons_returns_three_plain_sentences() -> None:
    """Reason builder picks top 3 positive contributions and formats plain sentences."""
    row = pd.Series(
        {
            "days_since_last_inspection": 120.0,
            "days_since_last_routine": 412.0,
            "last_result": "fail",
            "prior_inspections": 4,
            "prior_routine": 2,
            "prior_fails": 2,
            "prior_fail_rate_smoothed": 0.45,
            "days_since_last_fail": 120.0,
            "fails_365d": 1,
            "complaints_365d": 1,
            "reinspections_365d": 0,
            "violations_last": 5.0,
            "risk_level": 1,
            "facility_group": "restaurant",
            "establishment_age_days": 800.0,
            "month": 11,
            "day_of_week": 2,
        }
    )
    contribs = np.zeros(len(FEATURE_NAMES), dtype=float)
    contribs[FEATURE_NAMES.index("last_result")] = 0.42
    contribs[FEATURE_NAMES.index("days_since_last_routine")] = 0.31
    contribs[FEATURE_NAMES.index("violations_last")] = 0.25
    contribs[FEATURE_NAMES.index("prior_fails")] = -0.10

    reasons = top_reasons_for_row(row, contribs, top_n=3)
    assert len(reasons) == 3
    assert "Failed its last inspection" in reasons[0]
    assert "412 days since the last routine inspection" in reasons[1]
    assert "5 violations cited" in reasons[2]


def test_rank_lru_cache_eviction() -> None:
    """RankLRUCache evicts oldest unused key when capacity is exceeded."""
    cache = RankLRUCache(maxsize=2)
    cache.put(("2026-12-01", 10, 0.0), ([], 0))
    cache.put(("2026-12-02", 10, 0.0), ([], 1))
    assert cache.get(("2026-12-01", 10, 0.0)) is not None  # refreshes 12-01
    cache.put(("2026-12-03", 10, 0.0), ([], 2))  # evicts 12-02
    assert cache.get(("2026-12-02", 10, 0.0)) is None
    assert cache.get(("2026-12-01", 10, 0.0)) is not None


def test_batch_score_writes_parquet(tmp_path: Path) -> None:
    """Batch scoring writes ranking.parquet matching /rank schema."""
    champ_dir = Path("artifacts/champion")
    fixture = Path("tests/fixtures/inspections_sample.parquet")
    if not (champ_dir / "model.txt").exists() or not fixture.exists():
        pytest.skip("champion artifacts or sample fixture not present")

    hist = pd.read_parquet(fixture)
    score_date = (pd.to_datetime(hist["inspection_date"]).max() + pd.Timedelta(days=1)).strftime(
        "%Y-%m-%d"
    )
    cfg = Settings()
    out_dir = tmp_path / "preds"
    res = run_batch_score(
        cfg,
        date=score_date,
        k=20,
        explore=0.2,
        model_dir=champ_dir,
        processed_path=fixture,
        output_dir=out_dir,
    )
    out_file = Path(res["output_path"])
    assert out_file.exists()
    df = pd.read_parquet(out_file)
    assert not df.empty
    assert len(df) <= 20
    assert {"license", "score", "rank", "selection", "reasons_json"}.issubset(df.columns)
    assert "exploration" in set(df["selection"])


def test_reason_formatting_all_features_and_fallback() -> None:
    """All feature formatters and negative-only contribution fallback return 3 clean reasons."""
    from inspectfirst.serve.reasons import _format_feature_reason

    row = pd.Series(
        {
            "days_since_last_inspection": np.nan,
            "days_since_last_routine": np.nan,
            "last_result": "other",
            "prior_inspections": 1,
            "prior_routine": 0,
            "prior_fails": 1,
            "prior_fail_rate_smoothed": 0.25,
            "days_since_last_fail": np.nan,
            "fails_365d": 0,
            "complaints_365d": 2,
            "reinspections_365d": 1,
            "violations_last": np.nan,
            "risk_level": 2,
            "facility_group": "bakery",
            "establishment_age_days": np.nan,
            "month": 5,
            "day_of_week": 4,
        }
    )
    for feat in FEATURE_NAMES:
        text = _format_feature_reason(feat, row[feat])
        assert isinstance(text, str) and len(text) > 5

    # Only 1 positive contribution -> remaining 2 filled from largest magnitude
    contribs = np.full(len(FEATURE_NAMES), -0.05, dtype=float)
    contribs[FEATURE_NAMES.index("complaints_365d")] = 0.15
    contribs[FEATURE_NAMES.index("risk_level")] = -0.30
    contribs[FEATURE_NAMES.index("facility_group")] = -0.20

    reasons = top_reasons_for_row(row, contribs, top_n=3)
    assert len(reasons) == 3
    assert "2 complaints" in reasons[0]
