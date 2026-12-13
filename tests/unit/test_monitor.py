"""Unit tests for Phase 6 monitoring: drift, PSI, shadow eval, alerts, and reporting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from inspectfirst.config import AlertsConfig, Settings
from inspectfirst.data.socrata import SchemaMismatchError
from inspectfirst.features.build import FEATURE_NAMES
from inspectfirst.models.predictor import ChampionPredictor
from inspectfirst.monitor.alerts import evaluate_alerts
from inspectfirst.monitor.drift import compute_data_drift, compute_score_psi
from inspectfirst.monitor.performance import (
    compute_data_health,
    compute_served_followup,
    compute_shadow_performance,
)
from inspectfirst.monitor.report import run_monitoring


def _make_cfg(tmp_path: Path) -> Settings:
    cfg = Settings()
    cfg.paths.data_dir = tmp_path / "data"
    cfg.paths.reports_dir = tmp_path / "reports"
    cfg.paths.artifacts_dir = Path("artifacts")
    cfg.paths.logs_dir = tmp_path / "logs"
    return cfg


def test_compute_score_psi_identical_and_shifted() -> None:
    """PSI is ~0 for identical distributions, >0.2 when shifted, and safe on empty bins."""
    rng = np.random.default_rng(42)
    ref = rng.uniform(0.05, 0.55, size=1000)

    psi_same = compute_score_psi(ref, ref.copy(), n_bins=10)
    assert psi_same == pytest.approx(0.0, abs=1e-6)

    # Shifted entirely to high values so lower reference bins have 0 current observations
    shifted = rng.uniform(0.60, 0.99, size=500)
    psi_shifted = compute_score_psi(ref, shifted, n_bins=10)
    assert np.isfinite(psi_shifted)
    assert psi_shifted > 0.2

    # Edge cases: empty & constant reference scores
    assert compute_score_psi([], [0.1, 0.2]) == 0.0
    psi_const = compute_score_psi(np.full(50, 0.25), np.array([0.25, 0.8, 0.9]))
    assert np.isfinite(psi_const) and psi_const > 0.0


def test_compute_data_drift_evidently_and_empty_guard(tmp_path: Path) -> None:
    """Evidently DataDriftPreset writes HTML/JSON and detects drifted feature columns."""
    ref_path = Path("artifacts/champion/reference_sample.parquet")
    if not ref_path.exists():
        pytest.skip("artifacts/champion/reference_sample.parquet not present")

    ref_df = pd.read_parquet(ref_path)[list(FEATURE_NAMES)].head(300).copy()
    cur_df = ref_df.copy()
    cur_df["days_since_last_inspection"] = cur_df["days_since_last_inspection"].fillna(0.0) + 900.0
    cur_df["month"] = 12

    html_path = tmp_path / "drift.html"
    json_path = tmp_path / "drift.json"
    res = compute_data_drift(cur_df, ref_df, html_path, json_path=json_path)

    assert res["status"] == "ok"
    assert res["n_features"] == len(FEATURE_NAMES)
    assert res["drift_share"] > 0.0
    assert "days_since_last_inspection" in res["drifted_columns"]
    assert "month" in res["drifted_columns"]
    assert html_path.exists() and html_path.stat().st_size > 1000
    assert json_path.exists()

    # Empty current frame and all-NaN column are handled cleanly without crashing Evidently
    empty_res = compute_data_drift(cur_df.iloc[0:0], ref_df, tmp_path / "empty_drift.html")
    assert empty_res["status"] == "skipped_empty"
    assert empty_res["drift_share"] == 0.0
    assert empty_res["drifted_columns"] == []

    all_nan_cur = cur_df.head(20).copy()
    all_nan_cur["days_since_last_fail"] = np.nan
    nan_res = compute_data_drift(all_nan_cur, ref_df, tmp_path / "nan_col_drift.html")
    assert nan_res["status"] == "ok"
    assert "days_since_last_fail" in nan_res["skipped_empty_columns"]


def test_compute_data_health_and_mocked_schema_check(tmp_path: Path) -> None:
    """Data health reads freshness, 7d first_seen_at, quarantine_rate, and mocked schema."""
    reports_dir = tmp_path / "reports"
    val_dir = reports_dir / "validation"
    val_dir.mkdir(parents=True, exist_ok=True)
    (val_dir / "latest_validation.json").write_text(
        json.dumps({"pull_date": "2026-12-08", "passed": False, "quarantine_rate": 0.035}),
        encoding="utf-8",
    )

    history = pd.DataFrame(
        {
            "inspection_id": [1, 2, 3],
            "inspection_date": pd.to_datetime(["2026-11-20", "2026-12-01", "2026-12-05"]),
            "first_seen_at": [
                "2026-11-21T00:00:00Z",
                "2026-12-04T12:00:00Z",
                "2026-12-08T08:00:00Z",
            ],
        }
    )

    def _raise_mismatch() -> tuple[list[str], bool]:
        raise SchemaMismatchError("missing column results")

    health = compute_data_health(
        history,
        "2026-12-10",
        reports_dir,
        check_schema=True,
        schema_checker=_raise_mismatch,
    )
    assert health["data_max_date"] == "2026-12-05"
    assert health["freshness_days"] == 5
    assert health["rows_first_seen_7d"] == 2
    assert health["quarantine_rate"] == pytest.approx(0.035)
    assert health["schema_status"] == "changed"
    assert health["schema_changed"] is True


def test_compute_shadow_performance_respects_settle_window(tmp_path: Path) -> None:
    """Shadow evaluation scores only settled routine inspections in [D-settle-perf, D-settle]."""
    champ_dir = Path("artifacts/champion")
    fixture_path = Path("tests/fixtures/inspections_sample.parquet")
    if not (champ_dir / "model.txt").exists() or not fixture_path.exists():
        pytest.skip("champion artifacts or sample fixture not present")

    predictor = ChampionPredictor.from_dir(champ_dir)
    hist = pd.read_parquet(fixture_path)
    hist["inspection_date"] = pd.to_datetime(hist["inspection_date"])
    max_dt = hist["inspection_date"].max()

    cfg = _make_cfg(tmp_path)
    # Choose as_of_date = max_dt + settle_days so window ends right at max_dt
    as_of_date = (max_dt + pd.Timedelta(days=cfg.labels.label_settle_days)).strftime("%Y-%m-%d")
    cfg.monitoring.performance_window_days = 180

    perf = compute_shadow_performance(hist, predictor, cfg, as_of_date)
    assert perf["n_rows"] > 0
    assert perf["pr_auc"] is not None
    assert perf["lift_at_10"] is not None
    assert perf["brier_score"] is not None
    assert perf["b0_pr_auc"] is not None
    assert perf["b0_lift_at_10"] is not None
    assert isinstance(perf["champion_beats_b0"], bool)

    # Future date with no inspections in window yields 0 rows cleanly
    far_future = (max_dt + pd.Timedelta(days=365)).strftime("%Y-%m-%d")
    empty_perf = compute_shadow_performance(hist, predictor, cfg, far_future)
    assert empty_perf["n_rows"] == 0
    assert empty_perf["champion_beats_b0"] is None


def test_compute_served_followup_reads_jsonl(tmp_path: Path) -> None:
    """Served follow-up computes inspected share and fail rate with scheduling-bias note."""
    log_dir = tmp_path / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        {
            "request_id": "r1",
            "timestamp": "2026-11-01T10:00:00Z",
            "endpoint": "/rank",
            "params": {"date": "2026-11-01", "k": 2, "explore": 0.0},
            "model_version": "1",
            "predictions": [
                {"license": 101, "score": 0.4, "rank": 1, "selection": "model"},
                {"license": 102, "score": 0.3, "rank": 2, "selection": "model"},
                {"license": 103, "score": 0.2, "rank": 3, "selection": "model"},
            ],
        },
        # Single /score calls should not count as /rank top-k list
        {
            "request_id": "r2",
            "timestamp": "2026-11-02T10:00:00Z",
            "endpoint": "/score",
            "params": {"license": 999, "date": "2026-11-02"},
            "model_version": "1",
            "predictions": [{"license": 999, "score": 0.5, "rank": None, "selection": "single"}],
        },
    ]
    (log_dir / "predictions.jsonl").write_text(
        "\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8"
    )

    history = pd.DataFrame(
        {
            "license_": [101, 102, 103],
            "inspection_date": pd.to_datetime(["2026-11-10", "2026-11-15", "2026-10-01"]),
            "results": ["Fail", "Pass", "Fail"],
        }
    )

    followup = compute_served_followup(history, log_dir, "2026-12-01", lookback_days=60)
    assert followup["served_licenses"] == 3
    assert followup["inspected_count"] == 2
    assert followup["inspected_share"] == pytest.approx(2 / 3, rel=1e-4)
    assert followup["fail_count"] == 1
    assert followup["fail_rate"] == pytest.approx(0.5)
    assert "biased" in followup["note"].lower()


def test_evaluate_alerts_all_rules_and_consecutive_b0_losses() -> None:
    """Alert engine fires all Critical/Warning rules including 2-run B0 loss streak."""
    alerts_cfg = AlertsConfig(
        data_stale_days=10,
        quarantine_rate=0.02,
        drift_share_warning=0.3,
        score_psi_warning=0.2,
        pr_auc_ratio_critical=0.8,
        lift_top10_warning=1.3,
    )

    # 1st B0 loss without prior loss -> NO two_consecutive_b0_losses
    prior_ok = pd.DataFrame([{"date": "2026-12-09", "champion_beats_b0": True}])
    first_loss_alerts = evaluate_alerts(
        data_health={"as_of_date": "2026-12-10", "freshness_days": 2, "quarantine_rate": 0.0},
        drift_share=0.1,
        score_psi=0.05,
        shadow_performance={
            "n_rows": 50,
            "pr_auc": 0.25,
            "lift_at_10": 1.5,
            "champion_beats_b0": False,
        },
        test_pr_auc=0.29,
        alerts_cfg=alerts_cfg,
        history_df=prior_ok,
        current_date="2026-12-10",
    )
    assert "two_consecutive_b0_losses" not in {a["rule"] for a in first_loss_alerts}

    # 2nd consecutive B0 loss + all other breaches + simulate_alert
    prior_loss = pd.DataFrame([{"date": "2026-12-10", "champion_beats_b0": False}])
    all_alerts = evaluate_alerts(
        data_health={
            "as_of_date": "2026-12-11",
            "freshness_days": 15,
            "quarantine_rate": 0.05,
            "schema_changed": True,
            "schema_error": "missing column results",
        },
        drift_share=0.45,
        score_psi=0.35,
        shadow_performance={
            "n_rows": 50,
            "pr_auc": 0.15,
            "lift_at_10": 1.1,
            "champion_beats_b0": False,
        },
        test_pr_auc=0.29,
        alerts_cfg=alerts_cfg,
        history_df=prior_loss,
        current_date="2026-12-11",
        simulate_alert=True,
    )
    rules = {a["rule"]: a for a in all_alerts}
    assert set(rules.keys()) == {
        "data_stale_days",
        "quarantine_rate",
        "schema_change",
        "pr_auc_ratio_critical",
        "two_consecutive_b0_losses",
        "drift_share_warning",
        "score_psi_warning",
        "lift_top10_warning",
        "simulated_alert",
    }
    assert rules["two_consecutive_b0_losses"]["severity"] == "critical"
    assert rules["drift_share_warning"]["severity"] == "warning"


def test_run_monitoring_end_to_end_outputs_history_index_and_github_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_monitoring writes run artifacts, top_k.csv, history.csv, index.html, GITHUB_OUTPUT."""
    champ_dir = Path("artifacts/champion")
    fixture_path = Path("tests/fixtures/inspections_sample.parquet")
    if not (champ_dir / "model.txt").exists() or not fixture_path.exists():
        pytest.skip("champion artifacts or sample fixture not present")

    cfg = _make_cfg(tmp_path)
    hist = pd.read_parquet(fixture_path)
    max_dt = pd.to_datetime(hist["inspection_date"]).max()
    date_1 = (max_dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    date_2 = (max_dt + pd.Timedelta(days=2)).strftime("%Y-%m-%d")

    gh_output = tmp_path / "github_output.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(gh_output))

    summary_1 = run_monitoring(
        cfg,
        date=date_1,
        simulate_alert=True,
        check_schema=False,
        model_dir=champ_dir,
        processed_path=fixture_path,
        log_dir=cfg.paths.logs_dir,
    )

    run_dir_1 = cfg.paths.reports_dir / "monitoring" / date_1
    for fname in (
        "drift_recent.html",
        "drift_pool.html",
        "drift.json",
        "alerts.json",
        "summary.json",
        "top_k.csv",
    ):
        assert (run_dir_1 / fname).exists(), f"Missing {fname}"

    alerts_payload = json.loads((run_dir_1 / "alerts.json").read_text(encoding="utf-8"))
    assert alerts_payload["simulate_alert"] is True
    assert any(a["rule"] == "simulated_alert" for a in alerts_payload["alerts"])
    assert summary_1["alert_count"] == alerts_payload["alert_count"] >= 1

    assert gh_output.exists()
    assert f"alerts={summary_1['alert_count']}" in gh_output.read_text(encoding="utf-8")

    # Second run appends to history.csv and updates index.html + trend.png
    run_monitoring(
        cfg,
        date=date_2,
        simulate_alert=False,
        check_schema=False,
        model_dir=champ_dir,
        processed_path=fixture_path,
        log_dir=cfg.paths.logs_dir,
    )

    mon_dir = cfg.paths.reports_dir / "monitoring"
    history_df = pd.read_csv(mon_dir / "history.csv")
    assert len(history_df) == 2
    assert history_df["date"].tolist() == [date_1, date_2]

    index_path = mon_dir / "index.html"
    trend_path = mon_dir / "trend.png"
    assert index_path.exists()
    assert trend_path.exists() and trend_path.stat().st_size > 1000
    index_text = index_path.read_text(encoding="utf-8")
    assert f"{date_1}/drift_recent.html" in index_text
    assert f"{date_2}/drift_pool.html" in index_text
    assert "trend.png" in index_text
