"""Typed configuration loader for InspectFirst."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class ProjectConfig(BaseModel):
    """Top-level project metadata and reproducibility seed."""

    name: str = "inspectfirst"
    seed: int = 42


class PathsConfig(BaseModel):
    """Filesystem directories for data, reports, artifacts, and logs."""

    data_dir: Path = Path("data")
    reports_dir: Path = Path("reports")
    artifacts_dir: Path = Path("artifacts")
    logs_dir: Path = Path("logs")


class SocrataConfig(BaseModel):
    """Socrata SODA 2.1 API client configuration."""

    domain: str = "data.cityofchicago.org"
    dataset_id: str = "4ijn-s7e5"
    page_size: int = 50000
    timeout_s: int = 60
    max_retries: int = 6


class IngestConfig(BaseModel):
    """Incremental ingestion settings."""

    trailing_days: int = 30


class BBoxConfig(BaseModel):
    """Geographic bounding box for Chicago validation checks."""

    lat: tuple[float, float] = (41.60, 42.10)
    lon: tuple[float, float] = (-87.95, -87.50)


class ValidationConfig(BaseModel):
    """Data validation thresholds and geographic bounds."""

    max_quarantine_rate: float = 0.02
    min_rows_trailing_window: int = 300
    chicago_bbox: BBoxConfig = Field(default_factory=BBoxConfig)


class LabelsConfig(BaseModel):
    """Target label and routine inspection definitions."""

    routine_type: str = "canvass"
    positive: list[str] = Field(default_factory=lambda: ["Fail"])
    negative: list[str] = Field(default_factory=lambda: ["Pass", "Pass w/ Conditions"])
    label_settle_days: int = 14


class FeaturesConfig(BaseModel):
    """Point-in-time feature engineering parameters."""

    smoothing_m: int = 5
    top_facility_groups: int = 12
    window_days: int = 365


class SplitsConfig(BaseModel):
    """Time-based train/validation/test split configuration."""

    production_train_start: str = "2018-07-01"
    validation_months: int = 12
    test_months: int = 12


class LgbmGridConfig(BaseModel):
    """Hyperparameter grid for LightGBM training."""

    num_leaves: list[int] = Field(default_factory=lambda: [15, 31, 63])
    learning_rate: list[float] = Field(default_factory=lambda: [0.03, 0.1])
    min_child_samples: list[int] = Field(default_factory=lambda: [50, 200])


class ModelsConfig(BaseModel):
    """Model hyperparameters and training budget."""

    logreg_C: list[float] = Field(default_factory=lambda: [0.01, 0.1, 1.0, 10.0])
    lgbm_grid: LgbmGridConfig = Field(default_factory=LgbmGridConfig)
    early_stopping_rounds: int = 100
    max_rounds: int = 2000


class EvaluationConfig(BaseModel):
    """Evaluation metrics, replay windows, and slice thresholds."""

    top_fractions: list[float] = Field(default_factory=lambda: [0.10, 0.20])
    replay_window: str = "month"
    replay_sensitivity_window_days: int = 14
    slice_min_rows: int = 200


class PromotionConfig(BaseModel):
    """Champion/challenger promotion gate tolerances."""

    min_gain_over_b0_pr_auc: float = 0.02
    pr_auc_tolerance: float = 0.005
    brier_tolerance: float = 0.005
    lift_tolerance: float = 0.05


class PoolConfig(BaseModel):
    """Candidate establishment eligibility criteria for serving."""

    max_years_since_last: int = 3
    min_days_since_routine: int = 60
    exclude_latest_results: list[str] = Field(
        default_factory=lambda: ["Out of Business", "Business Not Located"]
    )


class ServingConfig(BaseModel):
    """API serving limits and cache settings."""

    max_k: int = 500
    max_explore: float = 0.5
    stale_days_allowed: int = 30
    cache_size: int = 64


class AlertsConfig(BaseModel):
    """Monitoring alert rule thresholds."""

    data_stale_days: int = 10
    quarantine_rate: float = 0.02
    drift_share_warning: float = 0.3
    score_psi_warning: float = 0.2
    pr_auc_ratio_critical: float = 0.8
    lift_top10_warning: float = 1.3


class MonitoringConfig(BaseModel):
    """Monitoring evaluation window and alert thresholds."""

    performance_window_days: int = 30
    alerts: AlertsConfig = Field(default_factory=AlertsConfig)


class ReplayConfig(BaseModel):
    """Historical drift replay experiment windows."""

    train_start: str = "2013-01-01"
    train_end: str = "2016-12-31"
    valid_end: str = "2017-06-30"
    score_start: str = "2017-07"
    score_end: str = "2021-12"
    retrain_lookback_months: int = 36


class MlflowConfig(BaseModel):
    """MLflow experiment and model registry names."""

    experiment: str = "inspectfirst"
    registered_model: str = "inspectfirst"


class Settings(BaseModel):
    """Complete typed settings for InspectFirst."""

    project: ProjectConfig = Field(default_factory=ProjectConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    socrata: SocrataConfig = Field(default_factory=SocrataConfig)
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    labels: LabelsConfig = Field(default_factory=LabelsConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    splits: SplitsConfig = Field(default_factory=SplitsConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    promotion: PromotionConfig = Field(default_factory=PromotionConfig)
    pool: PoolConfig = Field(default_factory=PoolConfig)
    serving: ServingConfig = Field(default_factory=ServingConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    replay: ReplayConfig = Field(default_factory=ReplayConfig)
    mlflow: MlflowConfig = Field(default_factory=MlflowConfig)

    def flatten(self) -> dict[str, Any]:
        """Return a flat dot-separated dictionary suitable for MLflow param logging."""
        flat: dict[str, Any] = {}

        def _walk(prefix: str, value: Any) -> None:
            if isinstance(value, dict):
                for k, v in value.items():
                    _walk(f"{prefix}.{k}" if prefix else str(k), v)
            elif isinstance(value, Path):
                flat[prefix] = str(value)
            elif isinstance(value, (list, tuple)):
                flat[prefix] = ",".join(str(x) for x in value)
            else:
                flat[prefix] = value

        _walk("", self.model_dump())
        return flat


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override dictionary into base dictionary."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file into a dictionary, returning empty dict if empty."""
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Configuration file must contain a YAML mapping: {path}")
    return data


def load_config(
    config_path: str | Path | None = None,
    override_path: str | Path | None = None,
) -> Settings:
    """Load YAML configuration into a validated Settings instance.

    If `config_path` is None, reads `INSPECTFIRST_CONFIG` or defaults to `configs/config.yaml`.
    If `override_path` is provided, deep-merges it on top of the base config.
    """
    resolved_base = Path(
        config_path or os.environ.get("INSPECTFIRST_CONFIG", "configs/config.yaml")
    )
    raw = _read_yaml(resolved_base)
    if override_path is not None:
        raw = _deep_merge(raw, _read_yaml(Path(override_path)))
    return Settings.model_validate(raw)
