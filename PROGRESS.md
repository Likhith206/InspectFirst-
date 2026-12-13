# InspectFirst Progress

## Phase 0: Bootstrap
Status: done

### Plan
1. Initialize project structure with `pyproject.toml` (Python 3.12, serving-only core dependencies, `train` and `dev` dependency groups, ruff/pytest config, and `inspectfirst` CLI entry point).
2. Add baseline repo files: `.gitignore`, `.dockerignore`, `.env.example`, MIT `LICENSE`, `DECISIONS.md`, and `Makefile`.
3. Create `configs/config.yaml` (exact schema from brief) and `configs/ci.yaml` (CI fixture overrides).
4. Implement typed config loader (`src/inspectfirst/config.py`), logging setup (`src/inspectfirst/logs.py`), and lazy-importing Typer CLI (`src/inspectfirst/cli.py`) with all 11 commands stubbed.
5. Add initial unit tests for config loading, logging, and CLI help/commands, plus `.github/workflows/ci.yml`.
6. Run `uv sync --all-groups`, lint, tests, and verify `inspectfirst --help`.

### What was built and why
- **Dependency split (`pyproject.toml` + `uv.lock`)**: Separated serving-only dependencies (`fastapi`, `uvicorn`, `pydantic`, `pandas`, `numpy`, `pyarrow`, `duckdb`, `lightgbm`, `pyyaml`, `typer`) from `train` (`mlflow`, `scikit-learn`, `pandera[pandas]`, `evidently`, `matplotlib`, `requests`) and `dev` (`pytest`, `pytest-cov`, `httpx`, `ruff`) dependency groups. *Why:* keeps the Docker serving image lean (< 700 MB) and fast to deploy while letting `uv sync --all-groups` install the full dev/training environment locally and in CI. *Interviewer question:* "Why not put everything in `[project.dependencies]`?" Answer: shipping MLflow, Evidently, and Matplotlib inside a production inference container bloats image size, increases CVE surface, and slows rollouts.
- **Typed YAML configuration (`src/inspectfirst/config.py`)**: Loaded `configs/config.yaml` and optional override YAMLs (`configs/ci.yaml`) through Pydantic v2 models (`Settings`) with deep-merge and `.flatten()` support. *Why:* catches typos and missing keys at startup rather than mid-training, enables small CI fixture overrides without duplicating the base config, and produces flat key/value pairs for MLflow parameter logging.
- **Secret-safe logging (`src/inspectfirst/logs.py`)**: Configured centralized logging with `_SecretRedactingFilter` attached across root handlers so `SOCRATA_APP_TOKEN` is automatically masked even if accidentally formatted.
- **Lazy-importing Typer CLI (`src/inspectfirst/cli.py`)**: Stubbed all 11 commands (`ingest`, `validate`, `eda`, `features`, `train`, `evaluate`, `promote`, `export`, `score`, `monitor`, `replay`) using `Annotated[..., typer.Option(...)]` (clean Ruff `B008` compliance) so `inspectfirst score` can run inside the serving image without importing training packages.
- **Verification**: `uv sync --all-groups`, `uv run ruff check .`, `uv run ruff format --check .`, `uv run pytest --cov=inspectfirst` (7 passed, 89% coverage), and `uv run inspectfirst --help` all passed. (`make` is not yet installed in the WSL2 Ubuntu environment, so the underlying `uv` commands were run directly.)

---

## Phase 1: Ingestion, validation and EDA
Status: done

### Plan
1. Probe `data.cityofchicago.org` (`columns.json`, `$select=count(*)`, and `$select=:*,*`) to verify current field names, computed region columns, and `:created_at` behavior.
2. Implement `src/inspectfirst/data/socrata.py` (SODA 2.1 client with token header if set, paging, exponential backoff + jitter on 429/5xx, runtime schema assertion against `columns.json`, and `:created_at` probing).
3. Implement `src/inspectfirst/data/clean.py` (deduplication, normalization, duplicate-license-date-type flagging, type casting) and `src/inspectfirst/data/ingest.py` (full and incremental upsert with `first_seen_at`, raw/processed Parquet, `snapshot_hash`).
4. Implement `src/inspectfirst/data/schemas.py` and `src/inspectfirst/data/validate.py` (`pandera.pandas` schema, batch checks, quarantine Parquet with `reason`, `validate --input PATH`).
5. Build `scripts/capture_fixture.py`, `tests/fixtures/corrupted_batch.parquet`, `tests/fixtures/micro_history.py`, and `scripts/eda.py` (`inspectfirst eda`), plus mocked unit tests.
6. Run full ingest, validate, capture fixture, generate EDA report, update `DECISIONS.md` and `PROGRESS.md`, and commit.

### What was built and why
- **Socrata SODA 2.1 client (`src/inspectfirst/data/socrata.py`)**: Added schema assertion against `columns.json` (`SchemaMismatchError` if expected columns disappear), automatic detection of `:@computed_region_vrxf_vc4k` (`community_area`), deterministic `$order=inspection_id` paging, and exponential backoff + jitter on HTTP 429/5xx/timeouts. *Why:* upstream schema drift or transient portal timeouts should either fail loudly or recover safely without partial silent data loss. *Interviewer question:* "Why pull a 30-day trailing window on incremental runs instead of `inspection_id > max_id`?" Answer: municipal inspection records can be corrected or backdated after initial publication, so a trailing `inspection_date` upsert catches late edits and corrections.
- **Cleaning & Snapshot Identity (`src/inspectfirst/data/clean.py`, `ingest.py`)**: Deduplicated on `inspection_id` (latest pull wins), normalized text fields (`inspection_type_norm`, `facility_type_norm`, `city_norm`), flagged missing/zero licenses (`864` rows) and same `(license_, inspection_date, inspection_type_norm)` collisions (`2,781` rows), preserved `first_seen_at` across upserts, and computed a deterministic SHA-256 `snapshot_hash` over sorted key columns.
- **Pandera Validation & Quarantine (`src/inspectfirst/data/schemas.py`, `validate.py`)**: Used `pandera.pandas` lazy validation to isolate invalid rows into `data/quarantine/pull_date=YYYY-MM-DD/rejected.parquet` with a `reason` column and enforce batch thresholds (`max_quarantine_rate = 0.02`, `min_rows_trailing_window = 300`). Verified that `inspectfirst validate --input tests/fixtures/corrupted_batch.parquet` rejects corrupted rows with exit code 1.
- **Live Ingest & EDA (`scripts/eda.py`, `scripts/capture_fixture.py`)**: Full ingest pulled **319,710** rows matching API `count(*) = 319,710` (`0` duplicate `inspection_id`, `0` quarantined rows, `data_max_date = 2026-12-09`, `snapshot_hash = fc057c5ea1ec...`). Captured stratified 150-license fixture (`2,259` rows) in `tests/fixtures/inspections_sample.parquet` and generated `reports/eda/eda.md` + 5 charts.

---

## Phase 2: Features and leakage
Status: done

### Plan
1. Define `FEATURES` (17 point-in-time features + dtypes) and `FeatureConfig` in `src/inspectfirst/features/build.py`.
2. Implement `build_features(history, requests, cfg)` in DuckDB SQL using a strict `h.inspection_date < r.as_of_date` join, shared by both training and serving.
3. Implement `compute_time_splits` and `build_training_dataset` to compute `base_fail_rate` and `facility_levels` strictly on the training window, drop zero-history routine rows, and save `data/features/training.parquet`.
4. Wire `inspectfirst features` in `src/inspectfirst/cli.py`.
5. Implement all 6 leakage tests in `tests/unit/test_leakage.py` plus hand-checked feature unit tests.
6. Run `inspectfirst features` on the full dataset, verify runtime (< 5 min) and split counts, update README feature table and `PROGRESS.md`, and commit.

### What was built and why
- **Single DuckDB point-in-time builder (`src/inspectfirst/features/build.py`)**: Implemented `build_features(history, requests, cfg)` with an explicit strict join `h.insp_dt < r.as_of_dt` and `ARG_MAX(..., STRUCT_PACK(dt := h.insp_dt, id := h.inspection_id))` for deterministic latest-prior lookups. *Why:* one SQL query powers training, evaluation, shadow monitoring, replay, and live serving—eliminating train/serve skew by construction. *Interviewer question:* "Why use `<` instead of `<=` on `inspection_date`?" Answer: Socrata dates lack intra-day timestamps, so two inspections on the same day (or the target inspection itself) could leak target-day information unless same-day records are strictly excluded.
- **Leakage-safe splits & category stability (`compute_time_splits`, `fit_feature_config`)**: Computed `data_end = 2026-11-25` (`data_max_date - 14d`), `test = 2025-11-01..2026-10-31` (6,660 rows, fail rate 21.85%), `valid = 2024-11-01..2025-10-31` (8,488 rows, fail rate 22.25%), and `train = 2018-07-01..2024-10-31` (44,277 rows, fail rate 24.74%). `base_fail_rate` (`0.24743`) and top 12 `facility_levels` were fit strictly on `train`, and `469` zero-history routine rows were dropped.
- **Full runtime & test verification**: Full feature generation across 319,710 history rows and 59,425 target rows completed in ~7 seconds (well under the 5-minute budget). All 6 leakage tests (future poisoning, same-day exclusion, target exclusion, train/serve parity, split order, category stability) plus hand-checked arithmetic passed.

---

## Phase 3: Models, evaluation and tracking
Status: done

### Plan
1. Verify MLflow 3.18.1 `lightgbm.log_model` (`name="model"`), `MlflowClient` alias APIs, and scikit-learn `IsotonicRegression` attributes.
2. Implement `baselines.py` (B0 status-quo proxy, B1 rule), `calibration.py` (JSON isotonic calibrator + `np.interp`), and `replay_metrics.py` (monthly and 14-day Chicago-style days-sooner replay).
3. Implement `evaluate.py` (PR-AUC, ROC-AUC, Brier, top-10/20% precision & lift, calibration PNG, slices CSV, gain & `pred_contrib` importance) and `train.py` (B0, B1, LogReg grid, LightGBM grid, MLflow logging, `@challenger` registration).
4. Implement `registry.py` (`promote`), `export.py` (`artifacts/champion/` + `champion_history.csv`), and serving-only `predictor.py`.
5. Wire `train`, `evaluate`, `promote`, and `export` in `cli.py`, add unit tests, run the full Phase 3 pipeline, verify test PR-AUC beats B0 by >= 0.02, and commit.

### What was built and why
- **Baselines (`src/inspectfirst/models/baselines.py`)**: Implemented `B0` (status-quo proxy by `risk_level` then `days_since_last_routine` with nulls first) and `B1` (prior-fail heuristic). *Why:* CDPH's exact scheduling rules are not public, so `B0` serves as an explicit, reproducible operational proxy alongside actual historical ordering. *Interviewer question:* "Why use PR-AUC and capacity replay instead of accuracy or hit rate?" Answer: routine fails are ~22% of visits and inspectors have fixed daily capacity; PR-AUC focuses on positive precision-recall trade-offs, while capacity replay measures how many days sooner failing kitchens are visited under the same daily schedule.
- **Models & Calibration (`train.py`, `calibration.py`)**: Tuned Logistic Regression (`M1`) over `logreg_C` and LightGBM (`M2`) over the 12-point grid with `average_precision` early stopping on validation (`2024-11-01..2025-10-31`). Best LightGBM (`num_leaves=15`, `lr=0.1`, `min_child_samples=200`, `iter=29`) achieved `valid PR-AUC = 0.3319` vs `B0 = 0.2557`, `B1 = 0.2803`, `M1 = 0.3246`. Fit isotonic calibration on validation and exported thresholds as JSON (`numpy.interp` at serving time, zero pickles).
- **Test Evaluation & Promotion (`evaluate.py`, `replay_metrics.py`, `registry.py`, `export.py`)**: On the held-out test window (`2025-11-01..2026-10-31`, `n=6,660`), `M2` achieved **PR-AUC = 0.2909** (`+0.0461` over `B0`'s `0.2447`, exceeding the `0.02` promotion bar), **Brier = 0.1665**, **Lift@10% = 1.55x**, **monthly replay = 2.56 days sooner** (`std=11.31`, first-half fail share `63.44%` vs `51.27%` actual), and `0` flagged slices (`>= 200` rows). Promoted `inspectfirst v1` to `@champion` in MLflow and exported `artifacts/champion/` (`0.36 MB`, `20,000` reference rows).

---

## Phase 4: Serving and Docker
Status: done

### Plan
1. Implement `src/inspectfirst/serve/reasons.py` (plain-English sentences from top 3 positive LightGBM `pred_contrib` values) and `src/inspectfirst/serve/pool.py` (DuckDB candidate pool, uniform seeded exploration, LRU cache, shared ranking engine).
2. Implement `src/inspectfirst/serve/schemas.py`, `src/inspectfirst/serve/app.py` (`/health`, `/ready`, `/model-info`, `/rank`, `/score`, `predictions.jsonl` logging, staleness validation), and `src/inspectfirst/serve/batch.py` (`inspectfirst score`).
3. Create multi-stage `docker/Dockerfile` (`uv sync --frozen --no-dev`, `libgomp1`, non-root user, `< 700 MB`) and add `api` service to `docker-compose.yml`.
4. Add unit and API `TestClient` tests, run `make docker-build up`, verify `/ready`, `/rank` latency (`< 2s`), `/score`, `predictions.jsonl`, and image size, then commit.

### What was built and why
- **Candidate pool, exploration & reason codes (`pool.py`, `reasons.py`)**: Filtered eligible licenses in DuckDB (`max_years_since_last=3`, `min_days_since_routine=60`, excluding `Out of Business` and `Business Not Located`), computed point-in-time features via the shared `build_features`, added date-seeded uniform exploration (`round(k * explore)` slots) to mitigate inspection feedback loops, and generated 3 plain-English reason sentences from LightGBM `pred_contrib` values only for the `k` returned rows. *Interviewer question:* "How did you hit < 1s cold `/rank` latency across 319k historical rows?" Answer: `register_serving_tables` materializes `history_tbl` and `insp_tbl` once in DuckDB at FastAPI startup, avoiding repeated pandas-to-DuckDB serialization per request, while `RankLRUCache(64)` serves repeated `(date, k, explore)` queries in ~0.01s.
- **FastAPI service & batch CLI (`app.py`, `schemas.py`, `batch.py`)**: Implemented `/health`, `/ready`, `/model-info`, `/rank`, and `/score` with Pydantic v2 schemas, `422` staleness/bounds checks, `404` unknown-license handling, and JSONL prediction logging (`logs/predictions.jsonl`). `inspectfirst score` shares `rank_pool` and writes `data/predictions/date=D/ranking.parquet`.
- **Multi-stage Docker & Compose (`docker/Dockerfile`, `docker-compose.yml`)**: Built with `uv sync --frozen --no-dev` (serving-only deps), `libgomp1`, non-root `appuser`, and trimmed test/Arrow-Flight/unused SciPy artifacts to achieve **681 MB** disk usage (`165 MB` compressed content size, `< 700 MB` limit). Verified live container `/ready` (`200`), `/rank?date=2026-12-10&k=30` (`pool_size=13,166`, **0.94s cold / 0.01s warm**), `/score`, `predictions.jsonl`, and `make score`.

---

## Phase 5: Test hardening and CI/CD
Status: done

### Plan
1. Add end-to-end fixture pipeline integration test (`tests/integration/test_pipeline.py`) covering features, train, evaluate, promote, and export in a temp directory with temporary SQLite MLflow.
2. Add model gate test (`tests/unit/test_model_gate.py`) validating `artifacts/champion/metadata.json` schema, `FEATURES` parity, and `>= 0.02` test PR-AUC gain over B0.
3. Harden unit test coverage across `reasons.py`, `app.py`, `socrata.py`, and `validate.py` to exceed 70% total coverage.
4. Add `scripts/ci_smoke.py`, expand `.github/workflows/ci.yml` (lint, pytest `--cov-fail-under=70`, smoke pipeline, PR Docker build, model gate), and create `.github/workflows/cd.yml` (GHCR push).
5. Verify all tests, smoke pipeline, and local leaky-join failure check (`<` -> `<=` fails `test_leakage.py`).

### What was built and why
- **End-to-end integration & gate tests (`test_pipeline.py`, `test_model_gate.py`)**: Tested the complete fixture pipeline (`features -> train -> evaluate -> promote -> export`) against a temporary SQLite MLflow store and verified the committed `artifacts/champion/metadata.json` matches `FEATURES` and beats `B0` test PR-AUC by `>= 0.02`. Total suite reached **37 passed** with **88.47% coverage** (exceeding the 70% CI gate).
- **CI/CD workflows (`ci.yml`, `cd.yml`, `scripts/ci_smoke.py`)**: Configured CI to run Ruff, pytest with `--cov-fail-under=70`, the fixture smoke pipeline, explicit model gate check, and PR Docker build, and added CD to publish lowercase `ghcr.io/<owner>/inspectfirst` images on `main` and `v*` tags.
- **Leakage trap & live CI/CD verification**: Verified `h.insp_dt < r.as_of_dt` -> `<=` locally and on GitHub Actions (`PR #1` on temporary branch `test/leaky-join`, CI run `49096110910`, which failed specifically in `tests/unit/test_leakage.py::test_future_poisoning`, `test_same_day_exclusion`, `test_target_exclusion`, and `test_replay.py`; PR #1 was then closed and `test/leaky-join` deleted). On `main`, CI run `49095790456` passed all checks and CD run `49095790514` pushed `ghcr.io/likhith206/inspectfirst:latest` and `ghcr.io/likhith206/inspectfirst:sha-e8f3f90` (`sha256:0a38e38c2b6195d445cd70f82e18faa6abce106559a9812ff7236cf3470fbeff`).

---

## Phase 6: Monitoring, replay and nightly
Status: done

### Plan
1. Implement `src/inspectfirst/monitor/` (`drift.py`, `performance.py`, `alerts.py`, `report.py`) with Evidently 0.7.x drift, 10-bin score PSI, delayed-label shadow evaluation, served-list follow-up, alerts (`--simulate-alert`, `$GITHUB_OUTPUT`), and `index.html`.
2. Implement `src/inspectfirst/replay/run.py` comparing Policy A (frozen), Policy B (retrain-on-alert with promotion gate), and Policy C (monthly retrain) over 2017–2021.
3. Implement `.github/workflows/nightly.yml` with cache, incremental ingest, score, monitor, `monitoring-data` branch commit, and `gh` issue deduplication.
4. Wire `monitor` and `replay` into `cli.py`, run `make monitor` and `make replay`, calibrate alert thresholds in `DECISIONS.md` / `configs/config.yaml`, run `make lint test`, and commit.

### What was built and why
- **Monitoring (`src/inspectfirst/monitor/`)**: Implemented Evidently 0.7.23 `DataDriftPreset` drift reports (`drift_recent.html`, `drift_pool.html`), 10-quantile-bin score PSI (`compute_score_psi`), delayed-label shadow evaluation (`[D - settle - 30d, D - settle]` scored with `@champion` vs `B0`), bias-labeled 60-day served-list follow-up, alert evaluation (`--simulate-alert`, `$GITHUB_OUTPUT`), `history.csv`, `top_k.csv`, and static `index.html` + `trend.png`. Live run on `2026-12-10` achieved `shadow_pr_auc = 0.3997` (vs `B0 = 0.2731`), `score_psi = 0.075`, `0` critical alerts, and `1` warning (`drift_share = 0.824`).
- **2017–2021 Drift Replay & Threshold Calibration (`src/inspectfirst/replay/run.py`)**: Trained `R0` (`2013–2016` train, `2017-01..06` valid) and evaluated 54 months (`2017-07..2021-12`). Calibrated `drift_share_warning` from `0.3` to `0.8` in `configs/config.yaml` and `DECISIONS.md` after observing baseline single-month drift share of `0.53–0.71` vs multi-year reference; under calibrated thresholds, `A_frozen` logged `32` alerts (score PSI `0.1649`, PR-AUC `0.3270`, Lift@10% `1.68x`), while `B_retrain_on_alert` triggered `19` retrains (`9` promotions), cut alerts to `23`, cut mean score PSI to `0.0921`, and improved Lift@10% to `1.71x`. Honestly observed that the July 2018 transition produced only a modest PR-AUC dip (`-0.0185`) while COVID-19 (`>= 2020-03`) drove the sharpest drop in monthly volume (`637 -> 485`) and surge in score PSI (`0.143 -> 0.229`).
- **Nightly Workflow (`.github/workflows/nightly.yml`)**: Configured `17 1 * * *` UTC schedule + `workflow_dispatch` (with `simulate_alert` boolean input), `actions/cache` for `data/processed/`, incremental ingest + validate + score + monitor, `monitoring-data` branch commit via worktree, and `gh` issue deduplication by rule under `monitoring-alert`. Verified live via `workflow_dispatch` (`simulate_alert=true`) on runs `49096306124` (cold ingest, `7m2s`) and `49097121329` (cached ingest, `1m14s`): both succeeded, `monitoring-data` received commits (`00a625abc5fe6454922712308d8894e18fe3a920`), and repeated triggers commented on existing issues `#2` (`drift_share_warning`) and `#3` (`simulated_alert`) rather than opening duplicates.

---

## Phase 7: Documentation and polish
Status: done

### Plan
1. Complete `README.md` covering problem context, 2019 critique response, Mermaid architecture, data/label/feature framing, monitoring, quickstart, CI/CD, 10-minute demo script, repo map, limitations, and Chicago Data Portal attribution.
2. Verify `MODEL_CARD.md` and `RUNBOOK.md` cover every Section 18 requirement with zero fabricated metrics and match calibrated thresholds.
3. Run `scripts/render_results.py` to populate `README.md` strictly from generated JSON/CSV reports and verify `--check`.
4. Run final `make lint test` and Definition-of-Done verification, update `PROGRESS.md`, and commit.

### What was built and why
- **Automated Results Rendering (`scripts/render_results.py`)**: Reads `reports/metrics/{test_metrics.json, slices.csv, feature_importance.csv}`, `artifacts/champion/metadata.json`, and `reports/replay/{replay_metrics.csv, replay_alerts.csv, replay_summary.md}` to render the entire `<!-- RESULTS:START --> ... <!-- RESULTS:END -->` block in `README.md`, with `--check` mode for drift-free doc verification. *Why:* guarantees every number in documentation comes straight from pipeline outputs rather than manual transcription.
- **Documentation Suite (`README.md`, `MODEL_CARD.md`, `RUNBOOK.md`)**: Documented how InspectFirst answers all five Kannan, Shapiro & Bilgic (2019) critiques, full ethical/selective-label/feedback-loop disclosures, slice fairness (`0` flagged slices >= 200 rows), calibrated alert playbooks (`drift_share_warning = 0.8`), rollback procedures, token rotation, and GitHub Actions scheduling caveats.
- **Final Verification**: `make lint`, `uv run python scripts/render_results.py --check`, `make test` (`49` tests passing, `90%` coverage), and live GitHub Actions (`CI`, `CD`, `Nightly`, and leaky-PR check) all verified cleanly against `https://github.com/Likhith206/InspectFirst-.git`.
