# InspectFirst Decision Log

All architectural, data, and operational decisions are recorded here as dated entries (Context, Decision, Evidence, Consequences).

---

## 2026-12-11 — Phase 0: Dependency Separation and Lazy CLI Imports
- **Context:** InspectFirst has a serving API container (`docker/Dockerfile`) that should stay slim (< 700 MB) and exclude heavy training/monitoring/plotting packages (`mlflow`, `evidently`, `scikit-learn`, `matplotlib`, `pandera`, `requests`).
- **Decision:** Declare only runtime/serving libraries under `[project.dependencies]` in `pyproject.toml`, place training/validation/monitoring tools under `[dependency-groups].train`, and place testing/linting tools under `[dependency-groups].dev`. Import heavy modules lazily inside each CLI subcommand in `src/inspectfirst/cli.py`.
- **Evidence:** Section 4 of `PROMPT.md` specifies `uv sync --frozen --no-dev` for the Docker serving image and requires `inspectfirst score` to run inside it.
- **Consequences:** `inspectfirst --help` and `inspectfirst score` execute with only core serving dependencies installed; training commands fail cleanly with an informative import error if run in a `--no-dev` serving image without the `train` group.

---

## 2026-12-11 — Phase 0: Installed Library Versions Verified in `uv.lock`
- **Context:** Section 1 (Rule 11) requires verifying installed library versions and noting API compatibility before implementation.
- **Decision:** Pin Python 3.12 (`.python-version`) and lock the initial dependency tree via `uv sync --all-groups`: `mlflow==3.18.1`, `evidently==0.7.23`, `pandera==0.36.0`, `duckdb==2.0.1`, `lightgbm==4.7.0`, `scikit-learn==1.10.0`, `pandas==3.1.2`, `fastapi==0.167.0`, `typer==0.29.3`.
- **Evidence:** Resolved and installed into `.venv` via `uv sync --all-groups` on 2026-12-11.
- **Consequences:** Subsequent phases will target the exact APIs of MLflow 3.18 (`name="model"` and aliases), Evidently 0.7.23 (`Report([DataDriftPreset()]).run(...)`), and Pandera 0.36 (`import pandera.pandas as pa`).

---

## 2026-12-11 — Phase 1: Pandas 3.1.2 + Pandera 0.36.0 String & Datetime Coercion
- **Context:** `pandas==3.1.2` defaults string columns to `StringDtype` (`str`) and timestamps to `datetime64[us]` rather than `object` and `datetime64[ns]`.
- **Decision:** Define Pandera string columns (`results`, `risk`) as `pa.Column(str, ..., coerce=True)` and timestamp column (`inspection_date`) with `coerce=True` in `src/inspectfirst/data/schemas.py`, and use `.astype("string").fillna("")` in `compute_snapshot_hash`.
- **Evidence:** Running Pandera validation against `micro_history` initially failed with `expected series 'results' to have type object, got str`, and `compute_snapshot_hash` hit `TypeError` on `pd.NA` in nullable `Int64`.
- **Consequences:** Validation and hashing behave identically on `pandas==3.1.2` in-memory frames and Parquet round-trips.

---

## 2026-12-11 — Phase 1: System Fields Probe (`:created_at`) & Publication Lag Tracking
- **Context:** Section 3 requires probing Socrata's `:created_at` and `:updated_at` to determine whether historical rows retain original creation timestamps or were reset by a dataset reload.
- **Decision:** Rely on `first_seen_at` recorded by `inspectfirst ingest` rather than Socrata `:created_at` for publication lag tracking.
- **Evidence:** `reports/validation/system_fields_probe.json` showed early 2010 rows all carry `:created_at = 2024-12-05T12:15:03.718Z` (`distinct_created_at = 4` across 40 head+tail rows), proving a bulk reload reset historical `:created_at` values on 2024-12-05.
- **Consequences:** Incremental runs preserve `first_seen_at` per `inspection_id` in `data/processed/inspections.parquet` to measure publication lag accurately going forward.

---

## 2026-12-11 — Phase 1: Routine Mapping, Labels, Exclusions & Regime Shifts
- **Context:** Phase 1 EDA across all 319,710 live Chicago inspections (2010-01-04 to 2026-12-09) must validate framing, exclusions, and regime-shift behavior around July 2018 and 2020.
- **Decision:**
  1. **Routine inspection:** `inspection_type_norm == "canvass"` (164,718 rows), strictly excluding `"canvass re-inspection"` (35,611 rows) and other follow-up/complaint types.
  2. **Label:** `results == "Fail"` -> 1; `"Pass"` or `"Pass w/ Conditions"` -> 0. Non-outcome results (`Out of Business`, `No Entry`, `Not Ready`, `Business Not Located`) stay in history features and are excluded from labelled modelling targets.
  3. **Exclusions:** 864 rows (0.27%) with missing or `<= 0` `license_` stay in processed data (`is_missing_or_zero_license=True`) and are excluded from modelling. 2,781 rows (0.87%) sharing `(license_, inspection_date, inspection_type_norm)` are flagged (`is_dup_license_date_type=True`).
  4. **Regime shifts:** Train production model from `2018-07-01` onward and retain pre-2018-07 data for historical feature warm-up and the drift replay experiment.
- **Evidence:** `reports/eda/eda.md` shows routine fail rate shifted from **21.43%** pre-2018-07-01 (mean 3.02 violations, max 23) to **24.07%** post-2018-07-01 (mean 3.49 violations, max 40), and moved from **22.35%** in 2019 to **25.15%** in 2020 and **24.59%** in 2021.
- **Consequences:** Single-food-code production training starts at `2018-07-01` while full historical records remain available for feature history and the 2017–2021 drift replay.

---

## 2026-12-11 — Phase 3: MLflow 3.18 Sklearn Serialization Format
- **Context:** `mlflow.sklearn.log_model` in `mlflow==3.18.1` defaults to `skops` serialization, which failed during `inspectfirst train` with `UntrustedTypesFoundException: ['numpy.dtype']` on the `scikit-learn==1.10.0` `ColumnTransformer` + `LogisticRegression` pipeline.
- **Decision:** Pass `serialization_format="cloudpickle"` to `mlflow.sklearn.log_model` for the `M1` comparison baseline while keeping `M2` (LightGBM) serialized natively via `mlflow.lightgbm.log_model` (`model.txt` in `artifacts/champion/`).
- **Evidence:** After setting `serialization_format="cloudpickle"`, all four MLflow runs (`B0`, `B1`, `M1`, `M2`) logged cleanly to `http://localhost:5000` and `@challenger` v1 passed the promotion gate (`PR-AUC = 0.2909`, `+0.0461` over `B0`'s `0.2447`).
- **Consequences:** Serving never loads `M1` or pickles—`artifacts/champion/` uses only LightGBM's text booster `model.txt` and JSON `calibrator.json`.

---

## 2026-12-12 — Phase 4: Materialized DuckDB Serving Tables & Docker Image Size Trim
- **Context:** Initial cold `/rank` across 319,710 historical rows took 4.34s (exceeding the 2s target) due to repeated pandas-to-DuckDB registration, and the unpruned Docker serving image was 973 MB uncompressed (exceeding the 700 MB target).
- **Decision:**
  1. Materialize `history_tbl` and `insp_tbl` once in an in-memory DuckDB connection during FastAPI lifespan startup (`register_serving_tables`), keeping the exact `build_features` SQL query unchanged for train/serve parity.
  2. Disable build-time bytecode compilation (`UV_COMPILE_BYTECODE=0`) and strip package `tests/`, `__pycache__/`, `pyarrow/include`, `*.a`, `libarrow_flight*`, and unused SciPy submodules in `docker/Dockerfile` while retaining `libarrow_substrait*` and `libarrow_s3*` required by `pyarrow`.
- **Evidence:** Cold `/rank?date=2026-12-10&k=30` dropped from 4.34s to **0.94s** (0.01s warm LRU hit), and `inspectfirst:local` dropped from 973 MB to **681 MB** disk usage (165 MB content size) with `/ready` returning 200.
- **Consequences:** Serving meets both the < 2s latency SLA and < 700 MB image budget while guaranteeing identical feature computation to offline training.

---

## 2026-12-12 — Phase 6: Pandas 3.1.2 Compatibility Shim for Evidently 0.7.23
- **Context:** `evidently==0.7.23` (`evidently/legacy/tests/data_integrity_tests.py`) imports `pandas.core.dtypes.common.infer_dtype_from_object`, which was removed in `pandas==3.1.2`.
- **Decision:** Alias `pandas.core.dtypes.common.infer_dtype_from_object = pd.api.types.infer_dtype` when absent right before importing `evidently` inside `src/inspectfirst/monitor/drift.py` and `src/inspectfirst/replay/run.py`, and skip all-null feature columns when computing drift.
- **Evidence:** All 7 monitoring unit tests and all 5 replay unit tests (plus the full 54-month 2017–2021 replay) executed Evidently `Report([DataDriftPreset()]).run(current_df, reference_df)` cleanly without downgrade or extra dependencies.
- **Consequences:** Monitoring and replay remain pinned to Evidently 0.7.23 and Pandas 3.1.2 without changing the Section 4 stack.

---

## 2026-12-12 — Phase 6: Delayed-Label Shadow Evaluation Design
- **Context:** Routine inspection outcomes arrive with publication and operational lag; evaluating predictions made today requires waiting weeks for ground-truth outcomes.
- **Decision:** Evaluate champion and `B0` in shadow mode on settled routine inspections dated `[D - label_settle_days - performance_window_days, D - label_settle_days]` using strict point-in-time `build_features` as of each inspection's own date, alongside an informational (explicitly bias-labeled) 60-day served-list follow-up check.
- **Evidence:** Section 13 items 4–5 of `PROMPT.md` specify this delayed-label shadow window to measure ongoing model performance free of CDPH scheduling selection bias.
- **Consequences:** Daily monitoring detects genuine model degradation (`pr_auc_ratio_critical`, `two_consecutive_b0_losses`, `lift_top10_warning`) within ~14–44 days without waiting for live served-list feedback loops.

---

## 2026-12-12 — Phase 6: Alert Threshold Calibration on 2017–2021 Replay
- **Context:** Starting alert thresholds (`drift_share_warning=0.3`, `score_psi_warning=0.2`, `pr_auc_ratio_critical=0.8`, `lift_top10_warning=1.3`) were evaluated across 54 monthly windows (`2017-07` to `2021-12`) in `inspectfirst replay`.
- **Decision:** Raise `monitoring.alerts.drift_share_warning` from `0.3` to `0.8`, and retain `score_psi_warning: 0.2`, `pr_auc_ratio_critical: 0.8`, `lift_top10_warning: 1.3`, `data_stale_days: 10`, and `quarantine_rate: 0.02`.
- **Evidence:** Under `drift_share_warning=0.3`, `drift_share_warning` fired on 54/54 months for `A_frozen` (mean drift share `0.642` pre-2018-07, `0.682` in `2018-07..2020-02`, `0.738` >= `2020-03`) because single-month slices naturally differ from a multi-year training reference on `month`, `establishment_age_days`, and `prior_inspections`. Raising `drift_share_warning` to `0.8` drops `drift_share_warning` alerts from 54/54 to 6/54 on `A_frozen` (catching `2019-12`: `0.941`, `2020-09..12`: `0.824–0.882`, `2021-11..12`: `0.882–0.941`), while `B_retrain_on_alert` retrains selectively (19 retrains, 9 promotions, 23 total alerts vs 32 frozen, cutting mean score PSI from `0.1649` to `0.0921`). Meanwhile `score_psi_warning=0.2` stayed quiet in normal 2017–2018 months and fired 19 times on frozen `R0` (mostly 2019–2020 COVID shift) vs 6 times under `B_retrain_on_alert`.
- **Consequences:** `B_retrain_on_alert` triggers selectively on genuine score/performance/extreme-covariate shifts rather than every month.
