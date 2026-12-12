"""Model gate test verifying committed champion metadata, feature parity, and B0 gain."""

from __future__ import annotations

import json
from pathlib import Path

from inspectfirst.config import load_config
from inspectfirst.features.build import FEATURE_NAMES

REQUIRED_METADATA_FIELDS = {
    "model_version",
    "mlflow_run_id",
    "created_at",
    "git_sha",
    "snapshot_hash",
    "data_max_date",
    "windows",
    "feature_names",
    "feature_dtypes",
    "facility_levels",
    "base_fail_rate",
    "metrics",
    "alerts",
}


def test_champion_model_gate() -> None:
    """Committed champion metadata satisfies schema, FEATURES parity, and B0 PR-AUC bar."""
    cfg = load_config(Path("configs/config.yaml"))
    meta_path = cfg.paths.artifacts_dir / "champion" / "metadata.json"
    assert meta_path.exists(), f"Champion metadata missing: {meta_path}"

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    missing = REQUIRED_METADATA_FIELDS - set(meta.keys())
    assert not missing, f"Champion metadata missing required fields: {missing}"

    assert meta["feature_names"] == list(FEATURE_NAMES)

    test_pr_auc = float(meta["metrics"]["test"]["pr_auc"])
    b0_pr_auc = float(meta["metrics"]["b0_test"]["pr_auc"])
    gain = test_pr_auc - b0_pr_auc
    assert gain >= cfg.promotion.min_gain_over_b0_pr_auc, (
        f"Champion test PR-AUC ({test_pr_auc:.4f}) does not beat B0 ({b0_pr_auc:.4f}) "
        f"by >= {cfg.promotion.min_gain_over_b0_pr_auc}"
    )
