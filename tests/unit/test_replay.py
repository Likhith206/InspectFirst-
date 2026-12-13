"""Unit tests for the historical drift replay module."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from inspectfirst.config import LgbmGridConfig, ModelsConfig, ReplayConfig, Settings
from inspectfirst.replay.run import (
    ALERTS_COLUMNS,
    METRICS_COLUMNS,
    _evaluate_month_alerts,
    _passes_promotion_gate,
    compute_score_psi,
    generate_replay_summary,
    run_replay,
)


def _make_synthetic_inspections(
    n_months_start: str = "2016-01",
    n_months: int = 30,
) -> pd.DataFrame:
    """Create deterministic synthetic routine+history data with a 2018-01 regime shift."""
    rng = np.random.default_rng(42)
    rows: list[dict[str, object]] = []
    insp_id = 1000
    periods = pd.period_range(n_months_start, periods=n_months, freq="M")

    # Seed initial history in 2015-11 and 2015-12 so every 2016+ license has prior_inspections > 0
    n_licenses = 50
    for lic_idx in range(n_licenses):
        lic = 50_000 + lic_idx
        insp_id += 1
        fail_init = lic_idx % 4 == 0
        rows.append(
            {
                "inspection_id": insp_id,
                "license_": lic,
                "inspection_date": pd.Timestamp("2015-11-15") + pd.Timedelta(days=lic_idx % 20),
                "inspection_type": "Canvass",
                "inspection_type_norm": "canvass",
                "facility_type": "Restaurant" if lic_idx % 2 == 0 else "Bakery",
                "facility_type_norm": "restaurant" if lic_idx % 2 == 0 else "bakery",
                "risk": "Risk 1 (High)" if lic_idx % 3 == 0 else "Risk 2 (Medium)",
                "results": "Fail" if fail_init else "Pass",
                "violations": "1. CLEAN | 2. TEMP" if fail_init else "1. CLEAN",
            }
        )

    for period in periods:
        month_start = period.to_timestamp(how="start")
        is_shifted = period >= pd.Period("2018-01", freq="M")
        for lic_idx in range(n_licenses):
            lic = 50_000 + lic_idx
            insp_id += 1
            # Pre-2018: high-risk + even licenses fail often. Post-2018: flips + higher rate.
            if not is_shifted:
                p_fail = 0.72 if (lic_idx % 3 == 0 and lic_idx % 2 == 0) else 0.12
                risk = "Risk 1 (High)" if lic_idx % 3 == 0 else "Risk 3 (Low)"
            else:
                p_fail = 0.80 if (lic_idx % 3 == 2) else 0.15
                risk = "Risk 3 (Low)" if lic_idx % 3 == 2 else "Risk 2 (Medium)"

            is_fail = bool(rng.random() < p_fail)
            rows.append(
                {
                    "inspection_id": insp_id,
                    "license_": lic,
                    "inspection_date": month_start + pd.Timedelta(days=int(lic_idx % 25)),
                    "inspection_type": "Canvass",
                    "inspection_type_norm": "canvass",
                    "facility_type": "Restaurant" if lic_idx % 2 == 0 else "Bakery",
                    "facility_type_norm": "restaurant" if lic_idx % 2 == 0 else "bakery",
                    "risk": risk,
                    "results": "Fail" if is_fail else "Pass",
                    "violations": "1. A | 2. B | 3. C" if is_fail else "1. A",
                }
            )
    return pd.DataFrame(rows)


def test_compute_score_psi_stability_and_shift() -> None:
    """PSI is near zero on identical samples, positive on shifted scores, safe on ties."""
    rng = np.random.default_rng(7)
    ref = rng.uniform(0.05, 0.45, size=1000)
    same = rng.uniform(0.05, 0.45, size=1000)
    shifted = rng.uniform(0.55, 0.95, size=500)

    assert compute_score_psi(ref, same) < 0.05
    assert compute_score_psi(ref, shifted) > 0.2

    # Isotonic step-function ties / constant scores do not crash
    tied = np.array([0.2] * 50 + [0.4] * 50)
    assert compute_score_psi(tied, tied) == pytest.approx(0.0)
    const = np.array([0.3] * 20)
    assert compute_score_psi(const, shifted) == pytest.approx(0.0)


def test_evaluate_month_alerts_and_consecutive_b0_losses() -> None:
    """Alert rules fire at configured thresholds and track two consecutive B0 losses."""
    cfg = Settings()
    m_bad = {
        "pr_auc": 0.18,
        "lift_at_10": 1.1,
        "drift_share": 0.85,
        "score_psi": 0.25,
    }
    m_b0 = {"pr_auc": 0.20}

    # First loss: should NOT fire two_consecutive_b0_losses yet
    alerts1, losses1 = _evaluate_month_alerts(
        policy="A_frozen",
        month="2020-03",
        m_model=m_bad,
        m_b0=m_b0,
        ref_pr_auc=0.30,  # 0.18 / 0.30 = 0.60 < 0.80
        consecutive_b0_losses=0,
        cfg=cfg,
    )
    assert losses1 == 1
    rules1 = {a["rule"] for a in alerts1}
    assert rules1 == {
        "pr_auc_ratio_critical",
        "drift_share_warning",
        "score_psi_warning",
        "lift_top10_warning",
    }

    # Second consecutive loss: fires two_consecutive_b0_losses
    alerts2, losses2 = _evaluate_month_alerts(
        policy="A_frozen",
        month="2020-04",
        m_model=m_bad,
        m_b0=m_b0,
        ref_pr_auc=0.30,
        consecutive_b0_losses=losses1,
        cfg=cfg,
    )
    assert losses2 == 2
    assert "two_consecutive_b0_losses" in {a["rule"] for a in alerts2}

    # Beating B0 resets consecutive loss counter
    alerts3, losses3 = _evaluate_month_alerts(
        policy="A_frozen",
        month="2020-05",
        m_model={"pr_auc": 0.28, "lift_at_10": 1.5, "drift_share": 0.1, "score_psi": 0.05},
        m_b0=m_b0,
        ref_pr_auc=0.30,
        consecutive_b0_losses=losses2,
        cfg=cfg,
    )
    assert losses3 == 0
    assert alerts3 == []


def test_promotion_gate_checks_all_tolerances() -> None:
    """Section 10 promotion gate enforces B0 margin, PR-AUC, Brier, and Lift@10 tolerances."""
    cfg = Settings()
    b0 = {"pr_auc": 0.20}
    active = {"pr_auc": 0.30, "brier_score": 0.17, "lift_at_10": 1.50}

    assert _passes_promotion_gate(
        {"pr_auc": 0.298, "brier_score": 0.172, "lift_at_10": 1.48},
        active,
        b0,
        cfg,
    )
    # Fails Brier tolerance (> 0.17 + 0.005)
    assert not _passes_promotion_gate(
        {"pr_auc": 0.31, "brier_score": 0.180, "lift_at_10": 1.55},
        active,
        b0,
        cfg,
    )
    # Fails B0 margin (< 0.20 + 0.02)
    assert not _passes_promotion_gate(
        {"pr_auc": 0.215, "brier_score": 0.17, "lift_at_10": 1.50},
        {"pr_auc": 0.215, "brier_score": 0.17, "lift_at_10": 1.50},
        b0,
        cfg,
    )


def test_run_replay_end_to_end_synthetic(tmp_path: Path) -> None:
    """Run full 3-policy replay on synthetic shifted history and check schemas + consistency."""
    df = _make_synthetic_inspections(n_months_start="2016-01", n_months=30)
    proc_path = tmp_path / "inspections.parquet"
    df.to_parquet(proc_path, index=False)

    cfg = Settings(
        models=ModelsConfig(
            lgbm_grid=LgbmGridConfig(num_leaves=[7], learning_rate=[0.1], min_child_samples=[10]),
            early_stopping_rounds=10,
            max_rounds=50,
        ),
        replay=ReplayConfig(
            train_start="2016-01-01",
            train_end="2017-06-30",
            valid_end="2017-12-31",
            score_start="2018-01",
            score_end="2018-06",
            retrain_lookback_months=12,
        ),
    )
    out_dir = tmp_path / "replay_out"
    res = run_replay(cfg, processed_path=proc_path, output_dir=out_dir)

    metrics_csv = Path(res["metrics_csv"])
    alerts_csv = Path(res["alerts_csv"])
    html_path = Path(res["report_html"])
    summary_md = Path(res["summary_md"])

    assert metrics_csv.exists()
    assert alerts_csv.exists()
    assert html_path.exists()
    assert summary_md.exists()
    expected_pngs = (
        "replay_pr_auc_lift.png",
        "replay_drift_psi.png",
        "replay_volume_fail_rate.png",
    )
    for png_name in expected_pngs:
        png_path = out_dir / png_name
        assert png_path.exists() and png_path.stat().st_size > 0
        assert png_name in html_path.read_text(encoding="utf-8")

    metrics_df = pd.read_csv(metrics_csv)
    alerts_df = pd.read_csv(alerts_csv)
    assert tuple(metrics_df.columns) == METRICS_COLUMNS
    assert tuple(alerts_df.columns) == ALERTS_COLUMNS
    assert len(metrics_df) == 18  # 3 policies x 6 months

    pol_a = metrics_df.loc[metrics_df["policy"] == "A_frozen"]
    pol_b = metrics_df.loc[metrics_df["policy"] == "B_retrain_on_alert"]
    pol_c = metrics_df.loc[metrics_df["policy"] == "C_monthly_retrain"]

    assert (pol_a["model_version"] == "R0").all()
    assert (~pol_a["retrained"].astype(bool)).all()
    assert (~pol_a["promoted"].astype(bool)).all()

    assert pol_b["retrained"].astype(bool).sum() >= 1
    assert pol_c["retrained"].astype(bool).all()
    assert pol_c["promoted"].astype(bool).all()

    # Check numeric consistency between replay_summary.md and CSVs
    summary_text = summary_md.read_text(encoding="utf-8")
    for pol, grp in metrics_df.groupby("policy", sort=False):
        mean_pr = f"{grp['pr_auc'].mean():.4f}"
        mean_b0 = f"{grp['b0_pr_auc'].mean():.4f}"
        assert f"`{pol}`" in summary_text
        assert mean_pr in summary_text
        assert mean_b0 in summary_text

    # Regenerating summary strictly from CSVs produces identical output
    regen_md = tmp_path / "regen_summary.md"
    generate_replay_summary(metrics_csv, alerts_csv, regen_md)
    assert regen_md.read_text(encoding="utf-8") == summary_text


def test_run_replay_on_sample_fixture(tmp_path: Path) -> None:
    """Replay handles real sparse fixture inspections cleanly without network access."""
    fixture = Path("tests/fixtures/inspections_sample.parquet")
    if not fixture.exists():
        pytest.skip("inspections_sample.parquet fixture not found")

    cfg = Settings(
        models=ModelsConfig(
            lgbm_grid=LgbmGridConfig(num_leaves=[7], learning_rate=[0.1], min_child_samples=[10]),
            early_stopping_rounds=10,
            max_rounds=40,
        ),
        replay=ReplayConfig(
            train_start="2013-01-01",
            train_end="2016-12-31",
            valid_end="2017-06-30",
            score_start="2017-07",
            score_end="2017-09",
            retrain_lookback_months=24,
        ),
    )
    out_dir = tmp_path / "fixture_replay"
    res = run_replay(
        cfg,
        processed_path=fixture,
        output_dir=out_dir,
        policies=("A_frozen", "B_retrain_on_alert"),
    )
    metrics_df = pd.read_csv(res["metrics_csv"])
    assert set(metrics_df["policy"]) == {"A_frozen", "B_retrain_on_alert"}
    assert len(metrics_df) >= 2
    assert Path(res["summary_md"]).exists()
    assert Path(res["report_html"]).exists()
