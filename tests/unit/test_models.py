"""Unit tests for Phase 3: baselines, calibration, classification metrics, and replay."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from inspectfirst.models.baselines import score_b0, score_b1
from inspectfirst.models.calibration import apply_calibrator, fit_isotonic_calibrator
from inspectfirst.models.evaluate import (
    compute_classification_metrics,
    compute_slices,
    precision_and_lift_at_fraction,
)
from inspectfirst.models.predictor import ChampionPredictor
from inspectfirst.models.replay_metrics import compute_replay_metrics


def test_b0_ordering_matches_spec() -> None:
    """B0 orders risk 1 > 2 > 3 > 0 and null routine days before long delays."""
    df = pd.DataFrame(
        [
            {"risk_level": 1, "days_since_last_routine": np.nan},
            {"risk_level": 1, "days_since_last_routine": 400.0},
            {"risk_level": 2, "days_since_last_routine": 900.0},
            {"risk_level": 3, "days_since_last_routine": 100.0},
            {"risk_level": 0, "days_since_last_routine": 50.0},
        ]
    )
    scores = score_b0(df)
    assert scores[0] > scores[1] > scores[2] > scores[3] > scores[4]
    assert scores[0] == pytest.approx(3 * 100_000 + 99_999)
    assert scores[1] == pytest.approx(3 * 100_000 + 400)


def test_b1_ordering_matches_spec() -> None:
    """B1 ranks prior fail last time first, then smoothed fail rate, then recency."""
    df = pd.DataFrame(
        [
            {
                "last_result": "fail",
                "prior_fail_rate_smoothed": 0.4,
                "days_since_last_inspection": 10.0,
            },
            {
                "last_result": "fail",
                "prior_fail_rate_smoothed": 0.2,
                "days_since_last_inspection": 300.0,
            },
            {
                "last_result": "pass",
                "prior_fail_rate_smoothed": 0.8,
                "days_since_last_inspection": 50.0,
            },
            {
                "last_result": "pass",
                "prior_fail_rate_smoothed": 0.8,
                "days_since_last_inspection": 20.0,
            },
        ]
    )
    scores = score_b1(df)
    assert scores[0] > scores[1] > scores[2] > scores[3]


def test_isotonic_calibrator_json_round_trip(tmp_path: Path) -> None:
    """Isotonic calibrator round-trips through JSON and preserves monotonicity/bounds."""
    rng = np.random.default_rng(42)
    raw = rng.uniform(0.0, 1.0, size=200)
    y = (raw > 0.6).astype(int)
    cal = fit_isotonic_calibrator(raw, y)

    cal_path = tmp_path / "calibrator.json"
    cal_path.write_text(json.dumps(cal), encoding="utf-8")
    loaded = json.loads(cal_path.read_text(encoding="utf-8"))

    preds = apply_calibrator(np.array([-0.5, 0.1, 0.5, 0.9, 1.5]), loaded)
    assert np.all((preds >= 0.0) & (preds <= 1.0))
    assert np.all(np.diff(preds) >= -1e-12)


def test_hand_checked_metrics_and_lift() -> None:
    """Hand-checked precision@k, lift@k, and PR-AUC on a 10-row synthetic example."""
    # 10 rows, 4 positives -> base_fail_rate = 0.4
    # Top 20% = 2 rows (highest scores: 0.9, 0.8 -> both label 1 => p@20 = 1.0, lift@20 = 2.5)
    y = np.array([1, 1, 0, 1, 0, 0, 1, 0, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05])
    p20, l20 = precision_and_lift_at_fraction(y, s, 0.20)
    assert p20 == pytest.approx(1.0)
    assert l20 == pytest.approx(2.5)

    m = compute_classification_metrics(y, s, is_probability=True, top_fractions=[0.10, 0.20])
    assert m["base_fail_rate"] == pytest.approx(0.4)
    assert m["precision_at_10"] == pytest.approx(1.0)
    assert m["lift_at_10"] == pytest.approx(2.5)
    assert 0.0 <= m["brier_score"] <= 1.0


def test_replay_metrics_hand_checked() -> None:
    """Hand-checked days-sooner calculation on a single 4-row monthly window."""
    df = pd.DataFrame(
        {
            "inspection_id": [1, 2, 3, 4],
            "inspection_date": pd.to_datetime(
                ["2025-01-01", "2025-01-11", "2025-01-21", "2025-01-31"]
            ),
            "label": [0, 0, 0, 1],
        }
    )
    # Give the failing row (id=4, actual=2025-01-31) the highest score -> assigned slot 2025-01-01
    scores = np.array([0.1, 0.2, 0.3, 0.9])
    res = compute_replay_metrics(df, scores)
    assert res["n_failures"] == 1
    assert res["days_sooner_mean"] == pytest.approx(30.0)
    assert res["days_sooner_median"] == pytest.approx(30.0)
    assert res["first_half_fail_share"] == pytest.approx(1.0)

    # 14-day window check
    res_14 = compute_replay_metrics(df, scores, window_days=14)
    assert res_14["n_windows"] == 3


def test_compute_slices_flags_large_disparity() -> None:
    """Slices with > 50% relative difference in precision@10 from overall are flagged."""
    n = 40
    df = pd.DataFrame(
        {
            "inspection_id": np.arange(1, n + 1),
            "community_area": [1] * 20 + [2] * 20,
            "zip": ["60601"] * n,
            "facility_group": ["restaurant"] * n,
            "label": [1, 1] + [0] * 18 + [0] * 20,
        }
    )
    scores = np.linspace(0.9, 0.1, n)
    slices = compute_slices(df, scores, slice_min_rows=20, overall_p10=0.5)
    assert not slices.empty
    ca1 = slices.loc[
        (slices["slice_dim"] == "community_area") & (slices["slice_value"] == "1")
    ].iloc[0]
    ca2 = slices.loc[
        (slices["slice_dim"] == "community_area") & (slices["slice_value"] == "2")
    ].iloc[0]
    assert bool(ca1["flagged_gt_50pct"]) is True  # p10=1.0 vs 0.5 -> +100%
    assert bool(ca2["flagged_gt_50pct"]) is True  # p10=0.0 vs 0.5 -> -100%


def test_champion_predictor_predicts_and_contribs() -> None:
    """Exported champion directory loads cleanly and produces calibrated scores + contribs."""
    champ_dir = Path("artifacts/champion")
    if not (champ_dir / "model.txt").exists():
        pytest.skip("artifacts/champion not yet exported")

    predictor = ChampionPredictor.from_dir(champ_dir)
    ref = pd.read_parquet(champ_dir / "reference_sample.parquet").head(10)
    probs = predictor.predict_proba(ref)
    contribs = predictor.predict_contribs(ref)

    assert probs.shape == (10,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert contribs.shape == (10, len(predictor.metadata["feature_names"]))
