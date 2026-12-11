"""Serving-only model predictor (LightGBM Booster + JSON isotonic calibrator)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from inspectfirst.features.build import FEATURE_NAMES, LAST_RESULT_LEVELS, FeatureConfig
from inspectfirst.models.calibration import apply_calibrator


@dataclass
class ChampionPredictor:
    """In-memory predictor loaded solely from artifacts/champion/ without MLflow/sklearn."""

    booster: lgb.Booster
    calibrator: dict[str, Any]
    metadata: dict[str, Any]
    feature_cfg: FeatureConfig

    @classmethod
    def from_dir(cls, model_dir: Path) -> ChampionPredictor:
        """Load booster, calibrator.json, and metadata.json from `model_dir`."""
        model_txt = model_dir / "model.txt"
        cal_json = model_dir / "calibrator.json"
        meta_json = model_dir / "metadata.json"

        for required in (model_txt, cal_json, meta_json):
            if not required.exists():
                raise FileNotFoundError(f"Required champion artifact missing: {required}")

        booster = lgb.Booster(model_file=str(model_txt))
        calibrator = json.loads(cal_json.read_text(encoding="utf-8"))
        metadata = json.loads(meta_json.read_text(encoding="utf-8"))

        feature_cfg = FeatureConfig(
            smoothing_m=int(metadata["feature_config"]["smoothing_m"]),
            top_facility_groups=int(metadata["feature_config"]["top_facility_groups"]),
            window_days=int(metadata["feature_config"]["window_days"]),
            routine_type=str(metadata["feature_config"]["routine_type"]),
            base_fail_rate=float(metadata["base_fail_rate"]),
            facility_levels=tuple(metadata["facility_levels"]),
        )
        return cls(
            booster=booster,
            calibrator=calibrator,
            metadata=metadata,
            feature_cfg=feature_cfg,
        )

    def _prepare_frame(self, features_df: pd.DataFrame) -> pd.DataFrame:
        x = features_df[list(FEATURE_NAMES)].copy()
        x["last_result"] = pd.Categorical(
            x["last_result"].where(x["last_result"].isin(LAST_RESULT_LEVELS), "other"),
            categories=list(LAST_RESULT_LEVELS),
            ordered=False,
        )
        fac_cats = list(dict.fromkeys([*self.feature_cfg.facility_levels, "other"]))
        x["facility_group"] = pd.Categorical(
            x["facility_group"].where(x["facility_group"].isin(fac_cats), "other"),
            categories=fac_cats,
            ordered=False,
        )
        return x

    def predict_proba(self, features_df: pd.DataFrame) -> np.ndarray:
        """Return calibrated failure probabilities for each row in `features_df`."""
        if features_df.empty:
            return np.array([], dtype=float)
        x = self._prepare_frame(features_df)
        raw = self.booster.predict(x)
        return apply_calibrator(raw, self.calibrator)

    def predict_contribs(self, features_df: pd.DataFrame) -> np.ndarray:
        """Return per-feature SHAP/Tree contributions (excluding bias column)."""
        if features_df.empty:
            return np.empty((0, len(FEATURE_NAMES)), dtype=float)
        x = self._prepare_frame(features_df)
        contribs = self.booster.predict(x, pred_contrib=True)
        return np.asarray(contribs[:, :-1], dtype=float)
