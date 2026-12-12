"""CI smoke pipeline on committed fixtures into a temporary directory."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from inspectfirst.config import load_config
from inspectfirst.features.build import build_training_dataset
from inspectfirst.models.evaluate import run_test_evaluation
from inspectfirst.models.export import export_champion
from inspectfirst.models.registry import promote_challenger
from inspectfirst.models.train import run_training


def main() -> None:
    fixture = Path("tests/fixtures/inspections_sample.parquet")
    if not fixture.exists():
        raise FileNotFoundError(f"Fixture not found: {fixture}")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        cfg = load_config(Path("configs/config.yaml"), Path("configs/ci.yaml"))
        cfg.paths.data_dir = tmp_path / "data"
        cfg.paths.reports_dir = tmp_path / "reports"
        cfg.paths.artifacts_dir = tmp_path / "artifacts"
        cfg.paths.logs_dir = tmp_path / "logs"

        os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{tmp_path / 'mlflow.db'}"

        feat_meta = build_training_dataset(cfg, processed_path=fixture)
        train_summary = run_training(cfg)
        eval_payload = run_test_evaluation(cfg)
        promote_challenger(
            cfg,
            force=not eval_payload["comparison"]["meets_promotion_bar"],
            reason="CI smoke pipeline run",
            decisions_path=tmp_path / "DECISIONS.md",
        )
        export_res = export_champion(cfg)
        print(
            f"CI smoke OK: rows={feat_meta['total_rows']}, "
            f"challenger=v{train_summary['challenger_version']}, "
            f"test_pr_auc={eval_payload['models']['M2']['pr_auc']:.4f}, "
            f"export={export_res['size_mb']} MB"
        )


if __name__ == "__main__":
    main()
