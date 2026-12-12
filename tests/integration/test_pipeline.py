"""End-to-end integration test of the fixture pipeline into a temporary directory."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from inspectfirst.config import load_config
from inspectfirst.features.build import FEATURE_NAMES, build_training_dataset
from inspectfirst.models.evaluate import run_test_evaluation
from inspectfirst.models.export import export_champion
from inspectfirst.models.predictor import ChampionPredictor
from inspectfirst.models.registry import promote_challenger
from inspectfirst.models.train import run_training


def test_fixture_pipeline_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run features -> train -> evaluate -> promote -> export on fixture in temp dirs."""
    fixture = Path("tests/fixtures/inspections_sample.parquet")
    if not fixture.exists():
        pytest.skip("inspections_sample.parquet fixture not found")

    cfg = load_config(Path("configs/config.yaml"), Path("configs/ci.yaml"))
    cfg.paths.data_dir = tmp_path / "data"
    cfg.paths.reports_dir = tmp_path / "reports"
    cfg.paths.artifacts_dir = tmp_path / "artifacts"
    cfg.paths.logs_dir = tmp_path / "logs"

    mlflow_db = tmp_path / "mlflow.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{mlflow_db}")

    # 1. Features
    feat_meta = build_training_dataset(cfg, processed_path=fixture)
    assert feat_meta["total_rows"] > 50
    assert (cfg.paths.data_dir / "features" / "training.parquet").exists()

    # 2. Train
    train_summary = run_training(cfg)
    assert train_summary["challenger_version"] == "1"
    assert "M2" in train_summary["valid_metrics"]

    # 3. Evaluate
    eval_payload = run_test_evaluation(cfg)
    assert (cfg.paths.reports_dir / "metrics" / "test_metrics.json").exists()
    assert (cfg.paths.reports_dir / "metrics" / "calibration_curve.png").exists()
    assert (cfg.paths.reports_dir / "metrics" / "slices.csv").exists()
    assert (cfg.paths.reports_dir / "metrics" / "feature_importance.csv").exists()
    assert "replay_monthly" in eval_payload
    assert "replay_sensitivity_14d" in eval_payload

    # 4. Promote (allow forced smoke promotion if tiny fixture is below 0.02 gain)
    decisions_tmp = tmp_path / "DECISIONS.md"
    promo = promote_challenger(
        cfg,
        force=not eval_payload["comparison"]["meets_promotion_bar"],
        reason="CI smoke fixture integration test",
        decisions_path=decisions_tmp,
    )
    assert promo["promoted"] is True

    # 5. Export (verify exported bundle loads cleanly)
    export_res = export_champion(cfg)
    champ_dir = Path(export_res["output_dir"])
    assert (champ_dir / "model.txt").exists()
    assert (champ_dir / "calibrator.json").exists()
    assert (champ_dir / "metadata.json").exists()
    assert (champ_dir / "reference_sample.parquet").exists()
    assert (cfg.paths.artifacts_dir / "champion_history.csv").exists()

    meta = json.loads((champ_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["feature_names"] == list(FEATURE_NAMES)

    predictor = ChampionPredictor.from_dir(champ_dir)
    ref = pd.read_parquet(champ_dir / "reference_sample.parquet").head(5)
    probs = predictor.predict_proba(ref)
    assert len(probs) == 5
