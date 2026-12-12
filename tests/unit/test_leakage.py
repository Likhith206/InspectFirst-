"""Point-in-time leakage tests and feature correctness unit tests (Section 7)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from tests.fixtures.micro_history import make_micro_history

from inspectfirst.config import load_config
from inspectfirst.features.build import (
    FEATURE_NAMES,
    FeatureConfig,
    build_features,
    build_training_dataset,
    register_history_table,
)


def _base_feature_cfg() -> FeatureConfig:
    return FeatureConfig(
        smoothing_m=5,
        top_facility_groups=12,
        window_days=365,
        routine_type="canvass",
        base_fail_rate=0.25,
        facility_levels=("restaurant", "bakery", "other"),
    )


def test_future_poisoning() -> None:
    """Adding extreme history rows on or after as_of_date must not alter features."""
    history = make_micro_history()
    cfg = _base_feature_cfg()
    req = pd.DataFrame({"license_": [1001], "as_of_date": ["2024-09-15"]})

    clean_feats = build_features(history, req, cfg)

    poisoned = history.copy()
    future_rows = pd.DataFrame(
        [
            {
                "inspection_id": 9991,
                "license_": 1001,
                "inspection_date": pd.Timestamp("2024-09-15"),
                "inspection_type": "Complaint",
                "inspection_type_norm": "complaint",
                "facility_type": "Liquor",
                "facility_type_norm": "liquor",
                "risk": "Risk 3 (Low)",
                "results": "Fail",
                "violations": "1. A | 2. B | 3. C | 4. D | 5. E",
            },
            {
                "inspection_id": 9992,
                "license_": 1001,
                "inspection_date": pd.Timestamp("2025-01-01"),
                "inspection_type": "Canvass Re-Inspection",
                "inspection_type_norm": "canvass re-inspection",
                "facility_type": "Liquor",
                "facility_type_norm": "liquor",
                "risk": "Risk 3 (Low)",
                "results": "Fail",
                "violations": "1. X",
            },
        ]
    )
    poisoned = pd.concat([poisoned, future_rows], ignore_index=True)
    poisoned_feats = build_features(poisoned, req, cfg)

    pd.testing.assert_frame_equal(clean_feats, poisoned_feats)


def test_same_day_exclusion() -> None:
    """A record dated D for license L must not affect features as of D."""
    history = make_micro_history()
    cfg = _base_feature_cfg()
    # License 1001 has an inspection on 2024-09-10 (inspection_id=104).
    req = pd.DataFrame({"license_": [1001], "as_of_date": ["2024-09-10"]})

    with_same_day = build_features(history, req, cfg)
    without_same_day = build_features(history.loc[history["inspection_id"] != 104].copy(), req, cfg)

    pd.testing.assert_frame_equal(with_same_day, without_same_day)
    # Only inspections 101, 102, 103 occurred strictly before 2024-09-10
    assert int(with_same_day["prior_inspections"].iloc[0]) == 3


def test_target_exclusion(tmp_path: Path) -> None:
    """A training row's own result/violations never leak into its features."""
    history = make_micro_history()
    cfg = _base_feature_cfg()
    # Inspection 102 on 2024-06-15 is a Fail with 2 violations.
    req = pd.DataFrame({"license_": [1001], "as_of_date": ["2024-06-15"]})

    feats_orig = build_features(history, req, cfg)
    assert int(feats_orig["prior_fails"].iloc[0]) == 0
    assert feats_orig["last_result"].iloc[0] == "pass"

    flipped = history.copy()
    flipped.loc[flipped["inspection_id"] == 102, "results"] = "Pass"
    flipped.loc[flipped["inspection_id"] == 102, "violations"] = "1. X | 2. Y | 3. Z | 4. W"
    feats_flipped = build_features(flipped, req, cfg)

    pd.testing.assert_frame_equal(feats_orig, feats_flipped)


def test_train_serve_parity(tmp_path: Path) -> None:
    """Training dataset pipeline and serving-style feature call produce identical vectors."""
    fixture = Path("tests/fixtures/inspections_sample.parquet")
    if not fixture.exists():
        pytest.skip("inspections_sample.parquet fixture not found")

    cfg = load_config(Path("configs/config.yaml"), Path("configs/ci.yaml"))
    cfg.paths.data_dir = tmp_path / "data"
    out_path = cfg.paths.data_dir / "features" / "training.parquet"

    meta = build_training_dataset(cfg, processed_path=fixture, output_path=out_path)
    train_df = pd.read_parquet(out_path)
    assert not train_df.empty

    # Simulate serving path using exported FeatureConfig and full history
    serve_cfg = FeatureConfig(
        **{
            **meta["feature_config"],
            "facility_levels": tuple(meta["feature_config"]["facility_levels"]),
        }
    )
    sample_rows = train_df.iloc[:15].copy()
    history_df = pd.read_parquet(fixture)
    requests = pd.DataFrame(
        {
            "license_": sample_rows["license_"].values,
            "as_of_date": sample_rows["inspection_date"].values,
        }
    )
    serve_feats = build_features(history_df, requests, serve_cfg)

    train_feats = sample_rows[list(FEATURE_NAMES)].reset_index(drop=True)
    for col in ("last_result", "facility_group"):
        train_feats[col] = pd.Categorical(
            train_feats[col], categories=serve_feats[col].cat.categories, ordered=False
        )
    pd.testing.assert_frame_equal(train_feats, serve_feats)

    import duckdb

    con = duckdb.connect(database=":memory:")
    try:
        register_history_table(con, history_df)
        cached_serve_feats = build_features(history_df, requests, serve_cfg, con=con)
    finally:
        con.close()
    pd.testing.assert_frame_equal(serve_feats, cached_serve_feats)


def test_split_order(tmp_path: Path) -> None:
    """Latest train date < earliest valid date, and latest valid date < earliest test date."""
    fixture = Path("tests/fixtures/inspections_sample.parquet")
    if not fixture.exists():
        pytest.skip("inspections_sample.parquet fixture not found")

    cfg = load_config(Path("configs/config.yaml"), Path("configs/ci.yaml"))
    cfg.paths.data_dir = tmp_path / "data"
    out_path = cfg.paths.data_dir / "features" / "training.parquet"
    build_training_dataset(cfg, processed_path=fixture, output_path=out_path)

    df = pd.read_parquet(out_path)
    train_dates = pd.to_datetime(df.loc[df["split"] == "train", "inspection_date"])
    valid_dates = pd.to_datetime(df.loc[df["split"] == "valid", "inspection_date"])
    test_dates = pd.to_datetime(df.loc[df["split"] == "test", "inspection_date"])

    assert not train_dates.empty
    assert not valid_dates.empty
    assert not test_dates.empty
    assert train_dates.max() < valid_dates.min()
    assert valid_dates.max() < test_dates.min()


def test_category_stability() -> None:
    """Unseen facility types at serving time map to 'other' with fixed category levels."""
    history = make_micro_history().copy()
    history.loc[history["license_"] == 1001, "facility_type_norm"] = "exotic pop-up kitchen"
    cfg = FeatureConfig(
        smoothing_m=5,
        top_facility_groups=2,
        window_days=365,
        routine_type="canvass",
        base_fail_rate=0.22,
        facility_levels=("restaurant", "grocery store", "other"),
    )
    req = pd.DataFrame({"license_": [1001], "as_of_date": ["2024-10-01"]})
    feats = build_features(history, req, cfg)

    assert str(feats["facility_group"].iloc[0]) == "other"
    assert tuple(feats["facility_group"].cat.categories) == (
        "restaurant",
        "grocery store",
        "other",
    )


def test_feature_values_hand_checked() -> None:
    """Verify exact numerical and categorical values on micro_history."""
    history = make_micro_history()
    cfg = _base_feature_cfg()
    req = pd.DataFrame({"license_": [1001], "as_of_date": ["2024-09-15"]})
    feats = build_features(history, req, cfg)
    row = feats.iloc[0]

    assert row["days_since_last_inspection"] == pytest.approx(5.0)
    assert row["days_since_last_routine"] == pytest.approx(92.0)
    # Inspection 104 (2024-09-10) was No Entry, so last outcome was 103 (Pass w/ Conditions)
    assert str(row["last_result"]) == "conditions"
    assert int(row["prior_inspections"]) == 4
    assert int(row["prior_routine"]) == 2
    assert int(row["prior_fails"]) == 1
    # 3 outcomes (Pass, Fail, Pass w/ Conditions), 1 fail -> (1 + 5*0.25) / (3 + 5) = 2.25/8
    assert row["prior_fail_rate_smoothed"] == pytest.approx(2.25 / 8.0)
    assert row["days_since_last_fail"] == pytest.approx(92.0)
    assert int(row["fails_365d"]) == 1
    assert int(row["complaints_365d"]) == 1
    assert int(row["reinspections_365d"]) == 1
    # Most recent prior record with violations text is 103 ("5. HANDWASHING - Comments: fixed")
    assert row["violations_last"] == pytest.approx(1.0)
    assert int(row["risk_level"]) == 1
    assert str(row["facility_group"]) == "bakery"
    assert row["establishment_age_days"] == pytest.approx(249.0)
    assert int(row["month"]) == 9
    assert int(row["day_of_week"]) == 6  # 2024-09-15 is a Sunday
