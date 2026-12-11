# InspectFirst: complete build brief for an AI coding agent

You are a senior machine learning engineer and MLOps architect. Build **InspectFirst** end to end in this repository. It is a production-style, fully reproducible ML system that ranks Chicago food establishments by their risk of failing their next routine health inspection. It is served through an API, tested and shipped by CI/CD, and monitored for data drift and model performance.

This brief is the single source of truth. Read all of it before writing any code, then work through the phases in Section 17 in order. If this file is not already at the repository root as `PROMPT.md`, save a copy there first.

---

## 1. Working rules (apply throughout)

1. **Phases and gates.** Work phase by phase (Section 17). Do not start a phase until the previous phase's acceptance checks pass. At the start of a phase, write a 5 to 10 line plan for it in `PROGRESS.md`. At the end of a phase, run `make lint test`, update `PROGRESS.md`, and commit using conventional commits (for example `feat(features): point-in-time history features`).
2. **Resuming.** If `PROGRESS.md` exists, read it and `DECISIONS.md` first, check that the repository matches what they say, and continue from the first unfinished item.
3. **Explain for the human.** At the end of each phase, add a "What was built and why" note to `PROGRESS.md` in plain language: design choices, trade-offs, and what an interviewer might ask about them. The human must be able to defend every decision.
4. **Truth over plan.** When real data contradicts this brief (field names, value sets, rates, dates), trust the data. Adapt, and record the evidence and decision in `DECISIONS.md` as a dated entry: context, decision, evidence, consequences.
5. **No fabricated numbers.** Every metric in the README, model card or any other document must come from files the pipeline writes (`reports/**/*.json`, `reports/**/*.csv`). Never type a metric by hand. If the model does not beat the baseline, say so plainly.
6. **No leakage.** Every feature is point-in-time correct and tests prove it (Section 7). Splits are by time only. Never tune on the test window.
7. **Tests never touch the network.** Use committed fixtures. Keep network calls in small functions that tests can mock.
8. **Secrets.** Read `SOCRATA_APP_TOKEN` from the environment. Commit `.env.example`, never `.env`. Never log tokens.
9. **Scope discipline.** Use only the stack in Section 4. If something truly needs another dependency, justify it in `DECISIONS.md` before adding it.
10. **Code quality.** Python 3.12, type hints throughout, docstrings on public functions, the `logging` module instead of `print` in library code, every path, date window, threshold and grid in `configs/*.yaml`, fixed seeds, and small functions that are easy to test.
11. **Verify library APIs.** Libraries change. Before using one, check the installed version's documentation or source. Where this brief shows an API call, treat it as a hint. If the installed version differs, follow the installed version and note it in `DECISIONS.md`.
12. **When to stop and ask the human.** Only for: the Socrata app token; creating the GitHub repository, adding secrets and enabling Actions, Packages or Pages; anything irreversible (force-push, deleting data or history, changing repository visibility); and the honest stop described in Section 9. Otherwise make the reasonable call, record it, and continue.

### What the human provides

- A free Socrata app token: create an account on data.cityofchicago.org, open Developer Settings, and create an app token. Store it in `.env` locally and as the GitHub Actions secret `SOCRATA_APP_TOKEN`.
- A public GitHub repository with Actions enabled, workflow permissions set to read and write, and GitHub Packages (GHCR) available.
- Docker Desktop (or Docker Engine with Compose), Git, and uv installed locally. On Windows, work inside WSL2 (Ubuntu) so `make`, Docker and uv behave as this brief assumes.

---

## 2. Product context

### The problem

- The Chicago Department of Public Health (CDPH) inspects about 16,000 licensed food establishments. At the time of the City's 2014 analytics pilot it had about three dozen inspectors. A 2016 City Inspector General audit found routine inspections ran behind required frequencies.
- The order in which establishments are visited decides how long an unsafe kitchen keeps serving.
- InspectFirst ranks establishments due a routine visit by their probability of failing it, so the same inspectors find failing kitchens sooner.
- Success means more failing establishments found earlier at a fixed inspection capacity, measured against the status-quo ordering.

### Precedent, and the critique this project must answer

- In September and October 2014, Chicago tested a model on two months of inspections and estimated critical violations would have been found about 7.5 days sooner. CDPH deployed a model in 2015. Code and pilot design: https://github.com/Chicago/food-inspections-evaluation
- A 2019 independent review (Kannan, Shapiro and Bilgic, https://arxiv.org/abs/1910.04906) found:
  1. the strongest predictors were inspector-cluster variables (which inspector was assigned), which is unfair to establishments;
  2. the seven-day headline came from a simulation assuming violations stay constant over the evaluation period, with a standard deviation of about 25 days;
  3. hit rate is a weak success metric;
  4. feedback loops are possible, for example inspectors treating flagged establishments differently;
  5. after the July 2018 food code change, old and new violation codes need mapping.
- InspectFirst must answer each point, and the README must say how:
  1. No inspector features. The public data has none; keep it that way and score the establishment.
  2. Report days-sooner with its spread, use shorter windows as a sensitivity check, and state the time-invariance assumption.
  3. Use PR-AUC, calibrated probabilities, lift and capacity-based replay metrics instead of hit rate.
  4. Support an exploration share in serving and explain the feedback-loop risk in the model card.
  5. Train the production model on data from July 2018 onward and keep earlier years for the drift replay. Mapping violation codes is a stretch goal.

### Users

CDPH inspectors and schedulers (primary users), diners, restaurant operators, and any organisation with more sites than inspectors, such as delivery platforms auditing partner kitchens, insurers and regulators.

### Facts the README may cite (with these sources)

- CDC estimates foodborne illness sickens 48 million people in the US each year, hospitalises 128,000 and kills 3,000: https://www.cdc.gov/food-safety/data-research/facts-stats/index.html
- Chicago retail food inspections in 2019: 16,504 total, 8,353 routine; Pass 28%, Pass w/ Conditions 48%, Fail 24%. In 2020: 12,827 total, 6,169 routine; Pass 45%, Pass w/ Conditions 30%, Fail 25%: https://www.chicago.gov/content/dam/city/depts/cdph/policy_planning/FoodProtServices-HlthCodeEnforcement-Oct2021.pdf
- On 1 July 2018 CDPH began enforcing the 2017 FDA Food Code, and Critical, Serious and Minor violations became Priority, Priority Foundation and Core: https://chicago.gov/city/en/depts/cdph/provdrs/food_safety/svcs/food-code-rules-update.html and https://www.chicago.gov/content/dam/city/depts/cdph/FoodProtection/ChicagoFoodCodeMajorChangesFinal2018.pdf
- About 16,000 licensed establishments: https://www.chicago.gov/city/en/depts/cdph/provdrs/food_safety/svcs/food_protection_program1.html
- 2014 pilot details: https://chicago.github.io/food-inspections-evaluation
- 2016 audit: https://igchicago.org/?p=28428

---

## 3. Data source

- Dataset: City of Chicago **Food Inspections**, id `4ijn-s7e5`, January 2010 to the present, refreshed regularly. It had about 318,000 rows in December 2026.
  - Portal: https://data.cityofchicago.org/Health-Human-Services/Food-Inspections/4ijn-s7e5
  - Rows (SODA 2.1): `https://data.cityofchicago.org/resource/4ijn-s7e5.json`
  - Metadata, including `rowsUpdatedAt`: `https://data.cityofchicago.org/api/views/4ijn-s7e5`
  - Columns: `https://data.cityofchicago.org/api/views/4ijn-s7e5/columns.json`
- Authentication: send `X-App-Token: $SOCRATA_APP_TOKEN` on every request for higher rate limits. The newer SODA3 endpoints (`/api/v3/views/.../query.json`) require a token or login; use the SODA 2.1 `/resource/` endpoint.
- API field names, checked in December 2026. Assert them at runtime against `columns.json` and fail loudly if they change:
  `inspection_id, dba_name, aka_name, license_, facility_type, risk, address, city, state, zip, inspection_date, inspection_type, results, violations, latitude, longitude, location`.
  Computed region fields exist as `:@computed_region_vrxf_vc4k` (Community Areas), `:@computed_region_43wa_7qmu` (Wards) and `:@computed_region_6mkv_f3dw` (Zip Codes). Request the community-area field explicitly in `$select` and store it as `community_area`. If it is unavailable, use `zip` for slices instead.
- Value sets from the portal's column statistics (December 2026; verify):
  - `results`: Pass (164,756), Fail (61,242), Pass w/ Conditions (47,114), Out of Business (26,008), No Entry (14,302), Not Ready (4,659), Business Not Located (96).
  - `risk`: Risk 1 (High), Risk 2 (Medium), Risk 3 (Low), All (rare).
  - `inspection_type` (most common): Canvass, License, Canvass Re-Inspection, Complaint, License Re-Inspection, Complaint Re-Inspection, Short Form Complaint, Non-Inspection, Suspected Food Poisoning, Consultation, License-Task Force, Tag Removal, Recent Inspection, Out of Business, Task Force Liquor 1475, Suspected Food Poisoning Re-inspection. Case and spacing vary; normalise (strip, casefold, collapse whitespace) before mapping.
  - `violations`: one text field. Individual violations are separated by ` | `; each starts with a number and title, often followed by `- Comments: ...`. Numbering and categories changed on 2018-07-01.
- Quirks to handle: duplicate reports (dedupe on `inspection_id`, then flag rows with the same license, date and type), `license_` equal to 0 or missing, messy `facility_type` and `city` values, rows outside Chicago, and `results` values that are not inspection outcomes.
- Paging: `$limit=50000`, `$offset`, `$order=inspection_id`. Date filter example: `$where=inspection_date >= '2026-11-01T00:00:00'`. Retry with exponential backoff and jitter on HTTP 429 and 5xx, use 60-second timeouts, and send a descriptive `User-Agent`.
- Incremental strategy: each run re-pulls a trailing window by `inspection_date` (`ingest.trailing_days`, default 30) and upserts on `inspection_id`, latest wins. This catches late-arriving and corrected rows. Record `first_seen_at` (UTC) for each new `inspection_id` so publication lag can be measured from now on.
- System fields: probe `$select=:*,*` for `:created_at` and `:updated_at`. A full dataset replace resets these for every row, so check whether `:created_at` actually varies across rows. If it does, store it and use it to estimate historical publication lag; otherwise rely on `first_seen_at`. Record the finding in `DECISIONS.md`.
- Storage (Parquet, all under `data/`, gitignored):
  - `data/raw/pull_date=YYYY-MM-DD/part-*.parquet`: immutable raw pulls exactly as received, plus `_pulled_at`.
  - `data/processed/inspections.parquet`: deduplicated, typed, normalised, validated.
  - `data/quarantine/pull_date=YYYY-MM-DD/rejected.parquet` with a `reason` column.
  - `data/features/`, `data/predictions/`.
- Snapshot identity: compute `snapshot_hash`, a SHA-256 over the processed table's sorted (`inspection_id`, `inspection_date`, `results`, `inspection_type`, `license_`), and record `data_max_date`. Log both to MLflow and to the model metadata.

---

## 4. Fixed technology stack

| Purpose | Tool |
| --- | --- |
| Language and environment | Python 3.12, uv (commit `uv.lock`), ruff for linting and formatting |
| HTTP | requests |
| Data | pandas, pyarrow (Parquet), DuckDB |
| Validation | Pandera with the pandas extra: `import pandera.pandas as pa` (the top-level `import pandera as pa` form is deprecated) |
| Models | scikit-learn (baselines, logistic regression, isotonic calibration, metrics), LightGBM |
| Tracking and registry | MLflow 3.x. Use aliases `@champion` and `@challenger`, never stages. Log models with `log_model(..., name="model")`; `artifact_path` is deprecated |
| Serving | FastAPI, Pydantic v2, Uvicorn |
| Monitoring | Evidently 0.7.x, pinned. Current API: `from evidently import Report`, `from evidently.presets import DataDriftPreset`, `snapshot = Report([DataDriftPreset()]).run(current_df, reference_df)` (current first), then `snapshot.save_html(path)` and `snapshot.dict()`. Older tutorials use a different API; ignore them |
| Charts in reports | matplotlib |
| CLI and config | Typer, PyYAML |
| Tests | pytest, pytest-cov, httpx (for FastAPI's TestClient) |
| Packaging | Docker (multi-stage), Docker Compose |
| CI/CD, scheduling, alerts | GitHub Actions, GitHub Container Registry (GHCR), GitHub Issues through the `gh` CLI |

Dependency layout in `pyproject.toml`:

- Project dependencies are serving-only: fastapi, uvicorn, pydantic, pandas, numpy, pyarrow, duckdb, lightgbm, pyyaml, typer.
- `[dependency-groups]`: `train = [mlflow, scikit-learn, "pandera[pandas]", evidently, matplotlib, requests]` and `dev = [pytest, pytest-cov, httpx, ruff]`.
- The serving image installs project dependencies only. The CLI must import heavy modules lazily inside each command, so `inspectfirst score` runs in the serving image.

Do not use: Airflow, Prefect, Dagster, Kubeflow, Kubernetes, Kafka, Feast or any feature store, Great Expectations, Prometheus, Grafana, Streamlit, notebooks in the pipeline, deep learning frameworks, or any paid service or service that needs a credit card. DVC is allowed only in Phase 8.

---

## 5. Repository layout

```
.
├── PROMPT.md                 # this brief
├── PROGRESS.md               # phase plans, status, "what was built and why"
├── DECISIONS.md              # dated decision log
├── README.md  MODEL_CARD.md  RUNBOOK.md  LICENSE (MIT)
├── pyproject.toml  uv.lock  Makefile  .env.example  .gitignore  .dockerignore
├── configs/
│   ├── config.yaml           # every path, window, threshold and grid
│   └── ci.yaml               # small overrides for CI smoke runs on fixtures
├── src/inspectfirst/
│   ├── __init__.py  config.py  logs.py  cli.py
│   ├── data/       socrata.py  ingest.py  clean.py  schemas.py  validate.py
│   ├── features/   build.py            # ONE feature builder for training AND serving
│   ├── models/     baselines.py  train.py  calibration.py  evaluate.py
│   │               replay_metrics.py  registry.py  export.py  predictor.py
│   ├── serve/      app.py  schemas.py  pool.py  reasons.py  batch.py
│   ├── monitor/    drift.py  performance.py  alerts.py  report.py
│   └── replay/     run.py
├── scripts/        eda.py  capture_fixture.py  render_results.py
├── artifacts/
│   ├── champion/              # exported deployable model, committed, under 20 MB
│   └── champion_history.csv
├── reports/                   # generated; gitignored except .gitkeep
├── data/  logs/  mlflow/      # gitignored
├── tests/
│   ├── fixtures/   inspections_sample.parquet  micro_history.py  corrupted_batch.parquet
│   ├── unit/
│   └── integration/
├── docker/Dockerfile
├── docker-compose.yml
└── .github/workflows/  ci.yml  cd.yml  nightly.yml
```

### `configs/config.yaml` (starting values; keep the keys)

```yaml
project: {name: inspectfirst, seed: 42}
paths: {data_dir: data, reports_dir: reports, artifacts_dir: artifacts, logs_dir: logs}
socrata:
  domain: data.cityofchicago.org
  dataset_id: 4ijn-s7e5
  page_size: 50000
  timeout_s: 60
  max_retries: 6
ingest: {trailing_days: 30}
validation:
  max_quarantine_rate: 0.02
  min_rows_trailing_window: 300
  chicago_bbox: {lat: [41.60, 42.10], lon: [-87.95, -87.50]}
labels:
  routine_type: canvass
  positive: [Fail]
  negative: [Pass, Pass w/ Conditions]
  label_settle_days: 14
features:
  smoothing_m: 5
  top_facility_groups: 12
  window_days: 365
splits:
  production_train_start: "2018-07-01"
  validation_months: 12
  test_months: 12
models:
  logreg_C: [0.01, 0.1, 1, 10]
  lgbm_grid: {num_leaves: [15, 31, 63], learning_rate: [0.03, 0.1], min_child_samples: [50, 200]}
  early_stopping_rounds: 100
  max_rounds: 2000
evaluation:
  top_fractions: [0.10, 0.20]
  replay_window: month
  replay_sensitivity_window_days: 14
  slice_min_rows: 200
promotion:
  min_gain_over_b0_pr_auc: 0.02
  pr_auc_tolerance: 0.005
  brier_tolerance: 0.005
  lift_tolerance: 0.05
pool:
  max_years_since_last: 3
  min_days_since_routine: 60
  exclude_latest_results: [Out of Business, Business Not Located]
serving: {max_k: 500, max_explore: 0.5, stale_days_allowed: 30, cache_size: 64}
monitoring:
  performance_window_days: 30
  alerts:
    data_stale_days: 10
    quarantine_rate: 0.02
    drift_share_warning: 0.3
    score_psi_warning: 0.2
    pr_auc_ratio_critical: 0.8
    lift_top10_warning: 1.3
replay:
  train_start: "2013-01-01"
  train_end: "2016-12-31"
  valid_end: "2017-06-30"
  score_start: "2017-07"
  score_end: "2021-12"
  retrain_lookback_months: 36
mlflow: {experiment: inspectfirst, registered_model: inspectfirst}
```

---

## 6. Problem framing and labels

- **Establishment key:** `license_` greater than 0. Rows with a missing or zero license stay in the processed data (flagged) but are excluded from modelling. An ownership change usually creates a new license; treat it as a new establishment and document this.
- **Routine inspection:** normalised `inspection_type` equal to `canvass` exactly, not `canvass re-inspection`. Confirm in the EDA and record the mapping.
- **Modelling rows:** routine inspections with an outcome and at least one prior inspection of the same license. Drop routine inspections with no prior history and log how many, because the serving pool only contains establishments with history.
- **Label:** `results == "Fail"` is 1; `Pass` or `Pass w/ Conditions` is 0. Other results (Out of Business, No Entry, Not Ready, Business Not Located) are excluded from modelling rows but kept in history.
- **History:** every inspection of any type feeds history features.
- **Production training window:** routine inspections from 2018-07-01 onward, so the model learns one food code. History before that date still feeds features.
- **Label settling:** `data_end = data_max_date − label_settle_days`. Rows after `data_end` count as unlabelled for evaluation.

---

## 7. Point-in-time features and leakage rules

One function builds features for training and for serving:

```python
def build_features(
    history: pd.DataFrame, requests: pd.DataFrame, cfg: FeatureConfig
) -> pd.DataFrame:
    """requests has columns [license_, as_of_date].
    Every feature uses only history rows with inspection_date < as_of_date (strict)."""
```

Implement it in DuckDB SQL: join requests to history on `license_` and `h.inspection_date < r.as_of_date` (strict), then aggregate per request. For training, `as_of_date` is the routine inspection's own date. For serving, it is the ranking date.

Keep a `FEATURES` constant with names and dtypes. Features:

| Name | Definition |
| --- | --- |
| `days_since_last_inspection` | Days since the most recent prior inspection of any type |
| `days_since_last_routine` | Days since the most recent prior routine inspection; null if none |
| `last_result` | Categorical: pass, conditions, fail or other, from the most recent prior inspection with an outcome |
| `prior_inspections` | Count of prior inspections of any type |
| `prior_routine` | Count of prior routine inspections |
| `prior_fails` | Count of prior Fail results of any type |
| `prior_fail_rate_smoothed` | (prior_fails + m·p) / (prior outcomes + m), with p the training-window base fail rate (stored in metadata and reused in serving) and m = `smoothing_m` |
| `days_since_last_fail` | Null if the establishment never failed |
| `fails_365d`, `complaints_365d`, `reinspections_365d` | Counts in the 365 days before `as_of_date`. Complaints are types containing "complaint" or "suspected food poisoning"; re-inspections are types containing "re-inspection" |
| `violations_last` | Number of ` \| `-separated items in the most recent prior inspection that has violations text |
| `risk_level` | 1, 2 or 3 from `risk` on the most recent prior record; "All" or missing becomes 0 |
| `facility_group` | Top `top_facility_groups` normalised facility types in the training window, from the most recent prior record; everything else becomes "other" |
| `establishment_age_days` | `as_of_date` minus the first inspection date seen for the license |
| `month`, `day_of_week` | Of `as_of_date` |

Optional in Phase 8: `tmax_3d_mean`, the mean daily maximum temperature over the 3 days before `as_of_date`, from the Open-Meteo archive (`https://archive-api.open-meteo.com/v1/archive`, latitude 41.88, longitude −87.63, `daily=temperature_2m_max`, `timezone=America/Chicago`, no key), cached to Parquet. The archive lags a few days, so recent dates need the forecast API's `past_days` option.

Never use as features: anything recorded at the target inspection (its results, violations or type), inspector identity, `dba_name` or address text, or raw location IDs (community area, ward, zip). Location is kept only for fairness slices.

### Leakage tests (all required, in `tests/unit/test_leakage.py`)

1. **Future poisoning:** compute features for license L on date D, add history rows for L dated on or after D with extreme values, recompute, and assert the features are identical.
2. **Same-day exclusion:** a record dated D for license L must not affect features as of D.
3. **Target exclusion:** a training row's own result never contributes to its features. Build a case where it would change the value if it leaked.
4. **Train/serve parity:** the training path and the API's pool path produce identical feature vectors for the same license and date.
5. **Split order:** the latest training date is before the earliest validation date, and the latest validation date is before the earliest test date.
6. **Category stability:** an unseen facility type at serving time maps to "other", and category levels come from the exported metadata.

---

## 8. Baselines, models and calibration

- **B0, status-quo proxy:** order by risk level (1, then 2, then 3, then 0), then by `days_since_last_routine` descending, with nulls first. Score = priority × 100,000 + min(days, 99,999), where priority maps risk level {1: 3, 2: 2, 3: 1, 0: 0} and null days become 99,999. Label it a proxy everywhere: CDPH's real scheduling rules are not public. The replay also compares against the actual historical order.
- **B1, rule:** failed last time first, then by `prior_fail_rate_smoothed`, then by `days_since_last_inspection`.
- **M1, logistic regression:** median imputation with missing indicators, standard scaling, one-hot categoricals. Tune C on validation over `logreg_C`.
- **M2, LightGBM:** binary objective, pandas `category` dtype with levels fixed from training, the grid in `lgbm_grid`, early stopping on validation, seed 42 and `deterministic=True`.
- **Calibration:** fit isotonic regression on the chosen model's validation predictions. Export it as JSON (`X_thresholds_`, `y_thresholds_`) and apply it in serving with `numpy.interp`, clipped to the range. No pickles in the serving path.
- **Selection:** choose by validation PR-AUC. Compute test metrics once, at the end. Never tune on test.

---

## 9. Evaluation (time-based)

Windows are computed from the data and can be overridden in config: test is the last `test_months` complete calendar months ending on or before `data_end`; validation is the `validation_months` before test; training runs from `production_train_start` to the day before validation.

Compute these for B0, B1, M1 and M2 on validation and test. Save to `reports/metrics/{split}_metrics.json` and log to MLflow:

- PR-AUC (average precision), ROC-AUC and base fail rate.
- Brier score and a 10-bin calibration curve PNG (probability models only).
- Precision and lift in the top 10% and top 20% of scores.
- **Replay metrics (Chicago-style):** split the test period into monthly windows, and into 14-day windows as a sensitivity check. Within each window keep the actual routine inspections and their actual daily slots. Sort establishments by score, highest first (ties broken by `inspection_id`), and assign them to the same slots in order. For each ordering (actual, B0, model) report the mean, median and standard deviation of days sooner that failing establishments are reached compared with their actual dates, and the share of failures placed in the first half of the window's slots. State the assumption that an establishment's outcome would have been the same on the earlier date.
- **Slices:** PR-AUC and top-10% precision by community area (or zip) and by `facility_group`, with at least `slice_min_rows` rows per slice. Write `reports/metrics/slices.csv` and flag any slice whose top-10% precision differs from the overall value by more than 50% relative.
- Feature importance (gain) and mean absolute contribution per feature from LightGBM's `pred_contrib=True`.

**The bar:** the champion must beat B0 on test PR-AUC by at least `min_gain_over_b0_pr_auc` (0.02). If it does not, stop after Phase 3, write the honest result into `PROGRESS.md` and the README draft, and ask the human how to proceed.

---

## 10. Tracking, registry, promotion and export

- **MLflow server** through Compose: `docker compose up -d mlflow` serves http://localhost:5000 with backend `sqlite:////mlflow/mlflow.db` and `--artifacts-destination /mlflow/artifacts`. Training reads `MLFLOW_TRACKING_URI` (default `http://localhost:5000`). CI uses a temporary `sqlite:///` file.
- **Every run logs:** the flattened config, git SHA, `snapshot_hash`, `data_max_date`, train, validation and test windows, row counts, the feature list, metrics, plots, the slices CSV, and the model via `mlflow.lightgbm.log_model(..., name="model", input_example=..., signature=...)`. Register it as `inspectfirst` and set the alias `challenger` on the new version.
- **Promotion gate** (`inspectfirst promote`): evaluate challenger and current champion on the challenger's test window. Promote only if challenger PR-AUC ≥ champion PR-AUC − `pr_auc_tolerance`, challenger Brier ≤ champion Brier + `brier_tolerance`, challenger top-10% lift ≥ champion lift − `lift_tolerance`, and the challenger beats B0 by `min_gain_over_b0_pr_auc`. With no champion yet, only the B0 condition applies. Write the comparison to `reports/promotion/<timestamp>.json`. On promotion, move the `champion` alias and run export. `--force` requires `--reason` and appends the reason to `DECISIONS.md`.
- **Export** (`inspectfirst export`) writes `artifacts/champion/`:
  - `model.txt`: the LightGBM booster.
  - `calibrator.json`.
  - `metadata.json`: model version, MLflow run id and model id, created_at, git SHA, snapshot hash, `data_max_date`, all windows, feature names, dtypes and category levels, base fail rate p, metrics including B0's (for the CI gate test), and the alert thresholds in force.
  - `reference_sample.parquet`: up to 20,000 rows of training-window features plus calibrated scores, used as the drift reference.

  Also append a row to `artifacts/champion_history.csv`. Keep the folder under 20 MB and commit it: it is the deployable artifact, while MLflow stays the system of record.
- **Rollback:** revert the commit that changed `artifacts/champion/` (CD rebuilds the previous image), or redeploy the previous image tag. Document both in `RUNBOOK.md`.

---

## 11. Serving API

- `src/inspectfirst/serve/app.py`. On startup, load `artifacts/champion` (`MODEL_DIR`) and `data/processed/inspections.parquet` (`DATA_DIR`) into an in-memory DuckDB. Fail fast with a clear message if either is missing.
- **Candidate pool for date D** (`pool.py`, config-driven): establishments with `license_` > 0 whose latest inspection before D is within `max_years_since_last` years, whose latest result is not in `exclude_latest_results`, and that have had no routine inspection in the last `min_days_since_routine` days. Their features come from `build_features` as of D.
- **Endpoints** (Pydantic response models; OpenAPI docs at `/docs`):
  - `GET /health`: liveness.
  - `GET /ready`: 200 only when the model and data are loaded, otherwise 503.
  - `GET /model-info`: model version, created_at, training windows, `data_max_date`, snapshot hash, test metrics and feature list.
  - `GET /rank?date=YYYY-MM-DD&k=50&explore=0.0`: the top k, each with license, dba_name, address, zip, facility_type, risk, score (calibrated probability), rank, selection ("model" or "exploration"), and reasons: the top three positive LightGBM contributions rendered as plain sentences, such as "Failed its last inspection" or "412 days since the last routine inspection". Validation: 1 ≤ k ≤ `max_k`; 0 ≤ explore ≤ `max_explore`; the date must be on or after the first data date and no more than `stale_days_allowed` days after `data_max_date`, otherwise return 422 with a "data too stale" message. Exploration fills round(k × explore) slots with a uniform random sample from the rest of the pool, seeded by the date so it is reproducible, and flags them "exploration".
  - `POST /score` with body `{"license": int, "date": "YYYY-MM-DD"}`: score and reasons for one establishment; 404 for an unknown license.
- **Prediction log:** write every response as one JSON line to `LOG_DIR/predictions.jsonl`: request id, timestamp, endpoint, parameters, model version, and the returned licenses with scores, ranks and selection.
- **Performance:** `/rank` for a pool of about 20,000 establishments must answer in under 2 seconds on a laptop CPU. Compute reason codes only for the rows returned, and cache results per (date, k, explore) with an LRU of `cache_size`.
- **Batch scoring:** `inspectfirst score --date D --k 100 --explore 0.1` writes `data/predictions/date=D/ranking.parquet` through the same code path as `/rank`.

---

## 12. Docker and Compose

- `docker/Dockerfile`, multi-stage:
  - Builder: `python:3.12-slim` with uv; `uv sync --frozen --no-dev` installs project dependencies only into `/opt/venv`. Follow uv's Docker integration guide: install dependencies in their own cached layer first, then the project.
  - Runtime: `python:3.12-slim`; `apt-get install -y --no-install-recommends libgomp1` (LightGBM needs OpenMP); a non-root user; copy the venv, `src/`, `configs/` and `artifacts/champion/`; `EXPOSE 8000`; a `HEALTHCHECK` on `/health`; `CMD ["uvicorn", "inspectfirst.serve.app:app", "--host", "0.0.0.0", "--port", "8000"]`.
  - Keep the image under 700 MB and record its size in `PROGRESS.md`.
  - `.dockerignore` excludes `data`, `mlflow`, `logs`, `reports`, `.git` and `tests`.
- `docker-compose.yml`:
  - `api`: builds the image, port 8000, mounts `./data:/app/data:ro` and `./logs:/app/logs`, sets `MODEL_DIR`, `DATA_DIR` and `LOG_DIR`.
  - `mlflow`: the official MLflow image (`ghcr.io/mlflow/mlflow`, pinned to a 3.x tag) or `python:3.12-slim` with a pinned mlflow; `mlflow server --backend-store-uri sqlite:////mlflow/mlflow.db --artifacts-destination /mlflow/artifacts --host 0.0.0.0 --port 5000`; volume `./mlflow:/mlflow`; port 5000.

---

## 13. Monitoring and alerting

`inspectfirst monitor --date D` writes `reports/monitoring/D/` and appends one row to `reports/monitoring/history.csv`.

1. **Data health:** freshness (D minus `data_max_date`), rows first seen in the last 7 days, the quarantine rate of the latest pull, and a schema check against `columns.json`.
2. **Data drift:** Evidently `DataDriftPreset`. Reference: features in `reference_sample.parquet`. Current: point-in-time features of routine inspections in the latest `performance_window_days` labelled days, and separately of today's candidate pool. Save HTML and JSON and extract the share of drifted features.
3. **Prediction drift:** PSI of calibrated scores against the reference, using 10 quantile bins from the reference (implement PSI yourself), plus the mean score.
4. **Performance with delayed labels (shadow evaluation):** with settle = `label_settle_days`, take routine inspections dated in [D − settle − `performance_window_days`, D − settle], build their features as of each inspection date, and score them with the current champion. Report PR-AUC, top-10% lift, Brier and base rate, plus PR-AUC and top-10% lift for B0 on the same rows. Because features are point-in-time correct, this measures how the current model performs on the newest outcomes. Note this design choice in `DECISIONS.md`.
5. **Served-list follow-up (informational):** of the establishments in served top-k lists over the last 60 days, the share later inspected and their fail rate. Label it as biased by CDPH's own scheduling.
6. **Alert rules** (in config; these are starting values, to be calibrated on the replay in Phase 6 with final values recorded in `DECISIONS.md`):
   - Critical: data stale more than `data_stale_days`; quarantine rate above `quarantine_rate`; schema change; shadow PR-AUC below `pr_auc_ratio_critical` × the champion's test PR-AUC; the champion failing to beat B0 on the shadow window for two consecutive runs.
   - Warning: drifted-feature share above `drift_share_warning`; score PSI above `score_psi_warning`; top-10% lift below `lift_top10_warning`.

   Write `alerts.json` with rule, severity, value, threshold and message. Exit with code 0, print a machine-readable summary, and in GitHub Actions write `alerts=<count>` to `$GITHUB_OUTPUT`. Add a `--simulate-alert` flag for testing.
7. **Index page:** `reports/monitoring/index.html`, a static table of the last 30 runs (date, freshness, drift share, PSI, PR-AUC, lift, alerts) linking to each run's reports, plus a matplotlib trend chart of PR-AUC and drift share.

---

## 14. Drift replay experiment (the centrepiece demo)

`inspectfirst replay` uses the `replay:` config.

- Train model R0 with the same pipeline: training rows from `train_start` to `train_end`, validation (for early stopping and calibration) up to `valid_end`. Its reference sample comes from its training window.
- Score each month from `score_start` to `score_end` with point-in-time features. For each month record volume, base fail rate, PR-AUC, top-10% lift, Brier, drifted-feature share and score PSI against R0's reference, and which alert rules fire.
- Compare policies:
  - **A, frozen:** R0 throughout.
  - **B, retrain on alert:** when alerts fire after month m (using month m's labels), train a challenger on the `retrain_lookback_months` months ending at m − 1, holding out the last 3 of those months for early stopping and calibration. Compare challenger and current model on month m with the promotion gate, and if the challenger wins, use it from month m + 1.
  - **C, monthly retrain (optional upper bound):** retrain every month on the trailing window.
- Outputs:
  - `reports/replay/replay_metrics.csv` and `reports/replay/replay_alerts.csv`.
  - `reports/replay/replay_report.html` with matplotlib charts: monthly PR-AUC and lift per policy with vertical markers at 2018-07-01 and 2020-03-01 and alert points; drifted-feature share and PSI per month; monthly routine volume and fail rate.
  - `reports/replay/replay_summary.md`, generated from the CSVs with no hand-typed numbers.
- Be honest: if July 2018 shows no detectable shift, the summary must say so.

---

## 15. CI/CD with GitHub Actions

Use the current major version of every action.

- **`ci.yml`** (pull requests and pushes to main):
  1. Check out; set up uv with `astral-sh/setup-uv`; run `uv sync --frozen --all-groups`.
  2. `uv run ruff check .` and `uv run ruff format --check .`.
  3. `uv run pytest --cov=inspectfirst --cov-fail-under=70`.
  4. Smoke pipeline on fixtures with `configs/ci.yaml`: features, train, evaluate and export into a temporary directory, with MLflow on a temporary SQLite file.
  5. `docker build` (no push) on pull requests.
  6. Model gate test: `artifacts/champion/metadata.json` has the required fields, its feature list equals the code's `FEATURES`, and its test PR-AUC beats B0's by at least 0.02.
- **`cd.yml`** (pushes to main and `v*` tags): build and push `ghcr.io/<owner>/inspectfirst`, tagged with the commit SHA and `latest`, using `docker/metadata-action`, `docker/login-action` (with `GITHUB_TOKEN`) and `docker/build-push-action`. Permissions: `contents: read`, `packages: write`. Image names must be lowercase.
- **`nightly.yml`** (a schedule on an off-the-hour minute such as `17 1 * * *` UTC, plus `workflow_dispatch`):
  1. Check out, set up uv and run `uv sync --frozen --all-groups`. Restore `data/processed/` from `actions/cache`; if missing, run a full ingest.
  2. Incremental ingest with the `SOCRATA_APP_TOKEN` secret, then validate.
  3. `inspectfirst score --date <today>`, then `inspectfirst monitor`.
  4. Upload `reports/monitoring/<date>/` as a workflow artifact.
  5. Commit `reports/monitoring/history.csv` and the day's top-k CSV to a `monitoring-data` branch.
  6. If `alerts` > 0, open an issue with `gh issue create` and the label `monitoring-alert`, unless an open issue for the same rule exists, in which case comment on it.
  7. Save the cache.

  Permissions: `contents: write`, `issues: write`.
- Put this in `RUNBOOK.md`: scheduled workflows only run from the default branch, and GitHub disables scheduled workflows in public repositories after 60 days without repository activity; re-enable them from the Actions tab.

---

## 16. CLI and Makefile

Typer CLI named `inspectfirst`, registered as a script entry point:

| Command | Purpose |
| --- | --- |
| `ingest [--full] [--trailing-days N]` | Pull from Socrata, write raw Parquet, upsert processed |
| `validate [--input PATH]` | Validate the latest pull or any file; quarantine; non-zero exit on failure |
| `eda` | Write `reports/eda/` |
| `features` | Build the training feature table with labels and splits |
| `train` | Fit baselines and models, select on validation, log to MLflow, register `@challenger` |
| `evaluate` | Test metrics, replay metrics, slices and plots for the challenger and baselines |
| `promote [--force --reason TEXT]` | Apply the promotion gate |
| `export` | Write `artifacts/champion/` |
| `score --date D [--k N] [--explore F]` | Batch ranking |
| `monitor [--date D] [--simulate-alert]` | Monitoring and alerts |
| `replay` | Drift replay experiment |

Makefile targets: `setup` (`uv sync --all-groups`), `lint`, `format`, `test`, `mlflow`, `ingest-full`, `ingest`, `validate`, `eda`, `features`, `train`, `evaluate`, `promote`, `export`, `pipeline` (ingest, validate, features, train, evaluate, promote, export), `score`, `monitor`, `replay`, `serve` (local Uvicorn with reload), `docker-build`, `up`, `down`, `clean`.

---

## 17. Phases and acceptance checks

### Phase 0: Bootstrap (first half of day 1)

Build: the uv project with dependency groups, ruff and pytest config, Makefile, config loader (YAML into typed settings), logging setup, the Typer CLI with every command stubbed, `PROGRESS.md`, `DECISIONS.md`, `.env.example`, `.gitignore`, MIT `LICENSE`, and a `ci.yml` that runs lint and tests.

Accept when: `make setup lint test` passes on a clean clone and `inspectfirst --help` lists every command.

### Phase 1: Ingestion, validation and EDA (rest of day 1)

Build:
- The Socrata client (paging, retries, token), full and incremental ingest with upsert and `first_seen_at`, cleaning and normalisation.
- The Pandera schema with batch checks and quarantine, and the `validate` command (including `--input PATH`).
- `scripts/capture_fixture.py`: about 150 licenses with their full histories, stratified by risk, at most 3,000 rows, saved to `tests/fixtures/inspections_sample.parquet`.
- `tests/fixtures/corrupted_batch.parquet` (for example an unknown `results` value and a future date) and `tests/fixtures/micro_history.py` (a tiny hand-built history for leakage tests).
- The EDA report (`reports/eda/eda.md` plus PNGs): monthly volume by inspection type; monthly routine fail rate with markers at 2018-07-01 and 2020-03-01; results share by year; the normalised inspection-type table; duplicates; license quirks; violations per inspection before and after 2018-07-01; top facility types; the `:created_at` probe result.

Accept when: raw row count equals the API's `$select=count(*)` at pull time and processed equals raw minus duplicates (report both); a validation report JSON exists; the quarantine test passes; the EDA report exists; and `DECISIONS.md` records the routine-type mapping, the label, the exclusions and what the data shows around July 2018 and 2020.

### Phase 2: Features and leakage (day 2)

Build: `build_features` in DuckDB; `data/features/training.parquet` with label and split columns; all six leakage tests; a feature table for the README draft.

Accept when: all tests pass, the full feature build takes under 5 minutes on a laptop, and row counts per split are logged.

### Phase 3: Models, evaluation and tracking (day 3)

Build: B0, B1, logistic regression, the LightGBM grid, calibration, all metrics including replay metrics on test, slices, importance; MLflow logging; registry and aliases; promotion; export.

Accept when: MLflow shows runs for B0, B1, logistic regression and LightGBM; `reports/metrics/test_metrics.json`, the calibration PNG and `slices.csv` exist; and `artifacts/champion/` is exported. If the bar in Section 9 is not met, make the honest stop.

### Phase 4: Serving and Docker (day 4)

Build: the candidate pool, reason codes, the API, prediction logging, batch scoring, the Dockerfile and Compose.

Accept when: `make docker-build up` works; `/ready` returns 200; `/rank?date=<tomorrow>&k=30` returns 30 items with three reasons each in under 2 seconds; `/score` works; API tests pass; `predictions.jsonl` is written; the image size is recorded.

### Phase 5: Test hardening and CI/CD (day 5)

Build:
- Unit tests for Socrata paging and retries (mocked), cleaning, the schema, features, metrics (hand-checked tiny cases), the calibration export and apply round trip, and reason codes.
- Integration tests: the fixture pipeline end to end, and the API through TestClient.
- The model gate test, coverage of at least 70%, and `cd.yml`.

Accept when: CI is green on GitHub, and a branch that changes `<` to `<=` in the feature join fails CI. Verify that, delete the branch, and describe it in the README.

### Phase 6: Monitoring, replay and nightly (day 6)

Build: the `monitor` command, alert rules, the index page, the `replay` command and report, `nightly.yml`, and issue creation with deduplication.

Accept when: `make monitor` and `make replay` produce all outputs; the replay report shows monthly metrics and alerts with an honest interpretation; the nightly workflow succeeds through `workflow_dispatch`; a simulated alert opens exactly one issue; and the calibrated thresholds are recorded in `DECISIONS.md`.

### Phase 7: Documentation and polish (day 7)

Build: README, `MODEL_CARD.md` and `RUNBOOK.md` (Section 18); `scripts/render_results.py`, which fills the README between `<!-- RESULTS:START -->` and `<!-- RESULTS:END -->` from the reports; a final pass over code and tests.

Accept when: following the README quickstart literally in a fresh clone works; every number in the README and model card comes from generated files; and every item in Section 19 is met.

### Phase 8: Stretch (only after Phase 7 passes)

The weather feature; a violation-level label with an old-to-new code mapping; GitHub Pages for the monitoring index page; free-tier hosting for the API (a hosted API also needs a processed-data snapshot, downloaded at startup or baked into the image); DVC.

---

## 18. Documentation requirements

- **README.md:** a one-paragraph pitch; the problem and impact, with sources; how InspectFirst answers the 2019 review (five bullets); architecture as a Mermaid diagram; data; framing, label and features; results, rendered automatically (B0, B1, logistic regression and LightGBM on test, plus the replay chart and summary); monitoring; a quickstart (token, setup, full ingest, pipeline, `docker compose up`, curl examples); CI/CD; a 10-minute demo script; a repository map; limitations; roadmap; data attribution to the City of Chicago Data Portal.
- **MODEL_CARD.md:** intended use (prioritising routine inspections as decision support for inspectors); out-of-scope uses (penalising establishments, replacing inspector judgement, other cities without retraining); data and label; features and deliberate exclusions; metrics overall and by slice; ethical considerations (selective labels, the feedback loop and the exploration share, neighbourhood disparities, inspector effects); caveats; versioning.
- **RUNBOOK.md:** for each alert, its meaning, likely causes, first checks and actions; how to retrain, promote and roll back; how to rebuild the data from scratch; how to rotate the Socrata token; the scheduled-workflow caveats.

---

## 19. Definition of done (the demo checklist)

1. `make pipeline` runs ingest, validate, features, train, evaluate, promote and export end to end from a clean clone, given a token.
2. `inspectfirst validate --input tests/fixtures/corrupted_batch.parquet` rejects the file with reasons and a non-zero exit code.
3. The MLflow UI shows every run with its data hash, metrics and plots, and the registered model has the `@champion` alias.
4. `docker compose up` serves the API; `/rank` returns ranked establishments with reasons; `/model-info` shows lineage.
5. CI runs lint, tests (including leakage tests), coverage and a smoke pipeline; a leaky change fails CI; pushes to main publish an image to GHCR.
6. `inspectfirst replay` produces the 2017 to 2021 report comparing the frozen model with retrain-on-alert.
7. The nightly workflow runs, writes monitoring outputs, and opens or updates alert issues without duplicates.
8. The README results, model card and runbook are complete, and every number in them is generated.

---

## 20. Never do these

- Random train/test splits, or tuning on the test window.
- Any feature computed with `<=` on dates, or from the target inspection.
- Hand-typed metrics in any document.
- Network calls in tests.
- Committing data, tokens, MLflow databases or large binaries (`artifacts/champion/` under 20 MB is the only exception).
- Adding tools outside Section 4.
- Claiming real-world impact beyond what the replay shows.
