# InspectFirst

**InspectFirst** is a production-style, reproducible machine learning and MLOps system that ranks Chicago food establishments by their calibrated probability of failing their next routine (`canvass`) health inspection—helping inspectors find unsafe kitchens sooner within fixed daily inspection capacity, served via FastAPI in Docker, tracked with MLflow 3.x, gated by CI/CD, and monitored with Evidently 0.7.x.

---

## Problem and Impact

Foodborne illness sickens an estimated **48 million** people in the United States each year, hospitalizing **128,000** and killing **3,000** ([CDC](https://www.cdc.gov/food-safety/data-research/facts-stats/index.html)). In Chicago, the Chicago Department of Public Health (CDPH) oversees roughly **16,000** licensed food establishments ([CDPH Food Protection](https://www.chicago.gov/city/en/depts/cdph/provdrs/food_safety/svcs/food_protection_program1.html)) with limited inspector capacity—about three dozen inspectors during the City's 2014 analytics pilot ([Chicago Food Inspections Evaluation](https://chicago.github.io/food-inspections-evaluation))—and a 2016 City Inspector General audit found routine inspections ran behind required frequencies ([OIG Audit](https://igchicago.org/?p=28428)).

Because inspectors cannot visit every establishment simultaneously, **inspection ordering determines how long an unsafe kitchen continues serving**:
- In 2019, CDPH conducted 16,504 retail food inspections (8,353 routine: 28% Pass, 48% Pass w/ Conditions, 24% Fail); in 2020, 12,827 total (6,169 routine: 45% Pass, 30% Pass w/ Conditions, 25% Fail) ([CDPH Oct 2021 Report](https://www.chicago.gov/content/dam/city/depts/cdph/policy_planning/FoodProtServices-HlthCodeEnforcement-Oct2021.pdf)).
- On **1 July 2018**, CDPH began enforcing the 2017 FDA Food Code, replacing Critical/Serious/Minor violation tiers with Priority/Priority Foundation/Core ([CDPH Rules Update](https://chicago.gov/city/en/depts/cdph/provdrs/food_safety/svcs/food-code-rules-update.html), [Major Changes PDF](https://www.chicago.gov/content/dam/city/depts/cdph/FoodProtection/ChicagoFoodCodeMajorChangesFinal2018.pdf)).

---

## Answering the 2019 Independent Review

In 2019, Kannan, Shapiro, and Bilgic ([arXiv:1910.04906](https://arxiv.org/abs/1910.04906)) audited Chicago's 2014–2015 inspection model and raised five methodological concerns. InspectFirst explicitly addresses each one:

1. **No inspector features:** The 2019 review found inspector-cluster variables were the strongest predictors, unfairly penalizing establishments based on who was assigned. InspectFirst uses zero inspector features (none exist in the public data) and scores purely on establishment history.
2. **Days-sooner variance & time-invariance disclosure:** Rather than reporting a single headline days-sooner average (~7.5 days in the 2014 pilot with ~25-day std), InspectFirst reports mean, median, and standard deviation across both monthly windows and a **14-day sensitivity check**, while explicitly stating the time-invariance assumption.
3. **PR-AUC, calibration, lift & capacity replay over hit rate:** Instead of raw hit rate, models are evaluated using PR-AUC, isotonic-calibrated Brier score, top-10%/20% precision & lift, and fixed-capacity slot-reassignment replay against actual order and status-quo proxy `B0`.
4. **Feedback-loop mitigation via exploration share:** Pure top-k ranking risks confirmation bias and starves lower-ranked sites of fresh outcomes. `/rank` and `inspectfirst score` reserve `round(k * explore)` slots for a reproducible, date-seeded uniform random sample from the rest of the pool (`selection = "exploration"`), and the [Model Card](MODEL_CARD.md) documents feedback-loop and selective-label risks.
5. **July 2018 Food Code regime boundary:** Production training begins at `2018-07-01` (one consistent FDA Food Code), while pre-2018 records remain in DuckDB history for point-in-time counts and power the 2017–2021 drift replay experiment. (Cross-era violation-code mapping is tracked as a Phase 8 stretch goal.)

---

## Architecture

```mermaid
flowchart LR
    S["Chicago Socrata API (4ijn-s7e5)"] -->|"SODA 2.1 + X-App-Token"| I["Ingest & Clean"]
    I -->|"Raw Parquet + Upsert"| P["data/processed/inspections.parquet"]
    I -->|"Pandera Schema"| Q["data/quarantine/ + reports/validation/"]
    P -->|"DuckDB Point-in-Time SQL (< as_of_date)"| F["features/build.py"]
    F -->|"train / valid / test"| T["Train B0, B1, M1, M2 + Isotonic"]
    T -->|"MLflow 3.x (@challenger -> @champion)"| M["MLflow Server + artifacts/champion/"]
    M -->|"LightGBM Booster + JSON Calibrator"| A["FastAPI /rank & /score (Docker)"]
    P -->|"In-Memory DuckDB Pool"| A
    A -->|"predictions.jsonl"| MON["Monitoring & Drift (Evidently 0.7.x + PSI)"]
    P -->|"Shadow Eval [D-44d .. D-14d]"| MON
    MON -->|"alerts > 0"| GH["GitHub Issues (gh deduplicated)"]
```

---

## Data

- **Source:** City of Chicago **Food Inspections** (`4ijn-s7e5`) via SODA 2.1 (`https://data.cityofchicago.org/resource/4ijn-s7e5.json`).
- **Schema & Quarantine:** Runtime schema assertion against `columns.json` detects upstream column changes or missing `:@computed_region_vrxf_vc4k` (`community_area`). Cleaning deduplicates on `inspection_id`, normalizes `inspection_type`, `facility_type`, and `city`, flags missing/zero `license_` rows and `(license_, inspection_date, inspection_type_norm)` collisions, and isolates invalid records into `data/quarantine/` with per-row reasons (`max_quarantine_rate: 0.02`).
- **Incremental Strategy & Snapshot Identity:** Each run re-pulls a 30-day `inspection_date` trailing window, upserts on `inspection_id`, preserves `first_seen_at` UTC timestamps (because a December 2024 bulk reload reset historical `:created_at`), and logs a deterministic SHA-256 `snapshot_hash` and `data_max_date`.

---

## Problem Framing, Labels, and Point-in-Time Features

- **Routine scope & label:** Target rows are routine inspections (`inspection_type_norm == "canvass"`), excluding re-inspections, complaints, and non-outcomes (`Out of Business`, `No Entry`, `Not Ready`, `Business Not Located`). `Fail` = `1`; `Pass` or `Pass w/ Conditions` = `0`. Routine visits with zero prior history (`license_ <= 0` or first-ever visit) are excluded from targets to match the live serving pool.
- **Strict point-in-time parity:** One DuckDB SQL query (`src/inspectfirst/features/build.py:build_features`) serves training, evaluation, shadow monitoring, replay, and live serving by joining `(license_, as_of_date)` strictly against `h.inspection_date < r.as_of_date`.

| Feature | Type | Definition |
| --- | --- | --- |
| `days_since_last_inspection` | `float64` | Days since the most recent prior inspection of any type |
| `days_since_last_routine` | `float64` | Days since the most recent prior routine (`canvass`) inspection; null if none |
| `last_result` | `category` | Outcome of the most recent prior inspection with an outcome (`pass`, `conditions`, `fail`, `other`) |
| `prior_inspections` | `int64` | Count of prior inspections of any type |
| `prior_routine` | `int64` | Count of prior routine (`canvass`) inspections |
| `prior_fails` | `int64` | Count of prior `Fail` results of any type |
| `prior_fail_rate_smoothed` | `float64` | `(prior_fails + m * p) / (prior_outcomes + m)` using training base fail rate `p` and `m=5` |
| `days_since_last_fail` | `float64` | Days since the most recent prior `Fail`; null if never failed |
| `fails_365d` | `int64` | Prior `Fail` results within the preceding 365 days |
| `complaints_365d` | `int64` | Prior complaint / suspected food poisoning inspections within 365 days |
| `reinspections_365d` | `int64` | Prior re-inspections within 365 days |
| `violations_last` | `float64` | Count of `\|`-separated violation items on the most recent prior inspection with violations text |
| `risk_level` | `int64` | `1`, `2`, or `3` from most recent prior `risk`; `All` or missing mapped to `0` |
| `facility_group` | `category` | Top 12 normalized facility types from the training window, else `other` |
| `establishment_age_days` | `float64` | Days between first observed inspection for the license and `as_of_date` |
| `month` | `int64` | Calendar month of `as_of_date` |
| `day_of_week` | `int64` | Day of week of `as_of_date` (`0=Monday .. 6=Sunday`) |

**Deliberate exclusions:** Inspector identifiers, establishment names/addresses, raw geographic IDs (`community_area`, `ward`, `zip`), and any attributes recorded at the target inspection.

---

<!-- RESULTS:START -->
## Results

### Model Comparison (Held-Out Test Window)

- **Champion version:** `v1` | **Test window:** `2025-11-01` to `2026-10-31` (`n = 6,660`, `1,455` fails, base fail rate `21.85%`)
- **Data snapshot:** `data_max_date = 2026-12-09`, `data_end = 2026-11-25`, `snapshot_hash = fc057c5ea1ec...`
- **Promotion bar check:** M2 PR-AUC gain over B0 = `+0.0461` (minimum required `0.02`, `meets_promotion_bar = True`)

| Model | PR-AUC | ROC-AUC | Brier | Precision@10% | Lift@10% | Precision@20% | Lift@20% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 (status-quo proxy) | 0.2447 | 0.5419 | — | 28.08% | 1.29x | 25.30% | 1.16x |
| B1 (last-fail heuristic) | 0.2839 | 0.6054 | — | 32.43% | 1.48x | 31.01% | 1.42x |
| M1 (Logistic Regression) | 0.2908 | 0.6229 | 0.1659 | 32.58% | 1.49x | 31.53% | 1.44x |
| M2 (LightGBM + Isotonic) | 0.2909 | 0.6214 | 0.1665 | 33.78% | 1.55x | 32.13% | 1.47x |

### Chicago-Style Capacity Replay on Test

> **Time-invariance assumption:** Assumes each failing establishment's inspection outcome would remain identical if reached on the reassigned earlier slot within the window.

| Window | Ordering | Days Sooner Mean | Median | Std | First-Half Fail Share |
| --- | --- | ---: | ---: | ---: | ---: |
| Monthly (12 windows) | Actual historical order | 0.00 | 0.0 | 0.00 | 51.27% |
| Monthly (12 windows) | B0 (status-quo proxy) | 0.69 | 0.0 | 12.20 | 54.64% |
| Monthly (12 windows) | B1 (last-fail heuristic) | 2.26 | 2.0 | 11.80 | 61.92% |
| Monthly (12 windows) | M2 (LightGBM + Isotonic) | 2.56 | 2.0 | 11.31 | 63.44% |
| 14-day sensitivity (26 windows) | Actual historical order | 0.00 | 0.0 | 0.00 | 49.69% |
| 14-day sensitivity (26 windows) | B0 (status-quo proxy) | 0.35 | 0.0 | 5.25 | 54.71% |
| 14-day sensitivity (26 windows) | B1 (last-fail heuristic) | 1.00 | 1.0 | 5.25 | 61.79% |
| 14-day sensitivity (26 windows) | M2 (LightGBM + Isotonic) | 1.15 | 1.0 | 4.97 | 63.23% |

### Slice Fairness Summary

- **Evaluated slices (`n >= 200`):** `8` slices (`flagged_gt_50pct` count: `0`)
- **Precision@10% range:** min `26.32%` (`facility_group=grocery store`, `n=382`) to max `50.00%` (`community_area=25`, `n=243`)

### Top 5 Features (LightGBM Gain & Mean |`pred_contrib`|)

| Rank | Feature (by Gain) | Gain | Feature (by Mean \|contrib\|) | Mean \|contrib\| |
| ---: | --- | ---: | --- | ---: |
| 1 | `prior_fail_rate_smoothed` | 3801.11 | `prior_fail_rate_smoothed` | 0.1918 |
| 2 | `violations_last` | 3171.54 | `violations_last` | 0.1512 |
| 3 | `facility_group` | 906.28 | `last_result` | 0.0485 |
| 4 | `days_since_last_routine` | 848.37 | `facility_group` | 0.0484 |
| 5 | `days_since_last_inspection` | 629.40 | `days_since_last_routine` | 0.0439 |

### Drift Replay Experiment (2017–2021)

| Policy | Months | Mean PR-AUC | Mean Lift@10% | Mean Brier |
| --- | ---: | ---: | ---: | ---: |
| A_frozen | 54 | 0.3270 | 1.68x | 0.1737 |
| B_retrain_on_alert | 54 | 0.3231 | 1.71x | 0.1738 |
| C_monthly_retrain | 54 | 0.3274 | 1.70x | 0.1734 |

- **Total replay alert events logged:** `79`
- **Chart:** ![Replay PR-AUC and Lift](reports/replay/replay_pr_auc_lift.png)

# InspectFirst Drift Replay Summary

Evaluated **54** monthly windows from **2017-07** to **2021-12**.

## Policy Comparison

| Policy | Months | Mean PR-AUC | Mean B0 PR-AUC | Gain vs B0 | Mean Lift@10% | Mean Brier | Mean Drift Share | Mean Score PSI | Retrains | Promotions | Alerts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_frozen` | 54 | 0.3270 | 0.2483 | +0.0787 | 1.68x | 0.1737 | 0.696 | 0.1649 | 0 | 0 | 32 |
| `B_retrain_on_alert` | 54 | 0.3231 | 0.2483 | +0.0747 | 1.71x | 0.1738 | 0.657 | 0.0921 | 19 | 9 | 23 |
| `C_monthly_retrain` | 54 | 0.3274 | 0.2483 | +0.0790 | 1.70x | 0.1734 | 0.622 | 0.1048 | 54 | 54 | 24 |

## Regime Shifts (2018-07 Food Code & 2020-03 COVID-19)

- **Pre-2018-07 (< 2018-07):** mean monthly volume **651.4**; mean fail rate **23.66%**; `A_frozen` PR-AUC **0.3262** (B0 **0.2486**, Lift@10% **1.63x**, Drift **0.642**, PSI **0.0834**); `B_retrain_on_alert` PR-AUC **0.3174** (B0 **0.2486**, Lift@10% **1.55x**, Drift **0.608**, PSI **0.0730**); `C_monthly_retrain` PR-AUC **0.3215** (B0 **0.2486**, Lift@10% **1.60x**, Drift **0.598**, PSI **0.0693**).
- **Post-2018-07 / Pre-COVID (2018-07 to 2020-02):** mean monthly volume **636.8**; mean fail rate **22.04%**; `A_frozen` PR-AUC **0.3077** (B0 **0.2294**, Lift@10% **1.66x**, Drift **0.682**, PSI **0.1432**); `B_retrain_on_alert` PR-AUC **0.3128** (B0 **0.2294**, Lift@10% **1.73x**, Drift **0.635**, PSI **0.0598**); `C_monthly_retrain` PR-AUC **0.3121** (B0 **0.2294**, Lift@10% **1.75x**, Drift **0.621**, PSI **0.0660**).
- **COVID & Post-2020-03 (>= 2020-03):** mean monthly volume **485.3**; mean fail rate **24.49%**; `A_frozen` PR-AUC **0.3451** (B0 **0.2654**, Lift@10% **1.72x**, Drift **0.738**, PSI **0.2290**); `B_retrain_on_alert` PR-AUC **0.3355** (B0 **0.2654**, Lift@10% **1.78x**, Drift **0.703**, PSI **0.1318**); `C_monthly_retrain` PR-AUC **0.3445** (B0 **0.2654**, Lift@10% **1.70x**, Drift **0.636**, PSI **0.1595**).

> **July 2018 Shift Observation:** Comparing `A_frozen` before `2018-07` vs `2018-07..2020-02`, PR-AUC changed by **-0.0185**, score PSI changed by **+0.0598**, and base fail rate changed by **-1.63%**.

## Alert Counts by Policy and Rule

| Policy | Rule | Severity | Count |
| --- | --- | --- | ---: |
| `A_frozen` | `drift_share_warning` | warning | 6 |
| `A_frozen` | `lift_top10_warning` | warning | 1 |
| `A_frozen` | `pr_auc_ratio_critical` | critical | 6 |
| `A_frozen` | `score_psi_warning` | warning | 19 |
| `B_retrain_on_alert` | `drift_share_warning` | warning | 3 |
| `B_retrain_on_alert` | `lift_top10_warning` | warning | 4 |
| `B_retrain_on_alert` | `pr_auc_ratio_critical` | critical | 10 |
| `B_retrain_on_alert` | `score_psi_warning` | warning | 6 |
| `C_monthly_retrain` | `drift_share_warning` | warning | 2 |
| `C_monthly_retrain` | `lift_top10_warning` | warning | 3 |
| `C_monthly_retrain` | `pr_auc_ratio_critical` | critical | 11 |
| `C_monthly_retrain` | `score_psi_warning` | warning | 8 |
<!-- RESULTS:END -->

---

## Monitoring and Alerting

`uv run inspectfirst monitor --date YYYY-MM-DD` writes daily drift, shadow performance, served-list follow-up, top-k rankings, and alert evaluations to `reports/monitoring/<date>/`, appends `reports/monitoring/history.csv`, and refreshes the static dashboard `reports/monitoring/index.html` (+ `trend.png`):

- **Data health:** Freshness (`D - data_max_date`), rows `first_seen_at` in the last 7 days, latest pull quarantine rate, and optional upstream schema check.
- **Data & prediction drift:** Evidently `0.7.23` `DataDriftPreset` against `artifacts/champion/reference_sample.parquet` (`20,000` training-window rows) for both recent settled inspections and today's candidate pool, plus 10-quantile-bin calibrated score PSI.
- **Delayed-label shadow evaluation:** Evaluates `@champion` vs `B0` on settled routine inspections in `[D - 44d, D - 14d]` using strict point-in-time features.
- **Calibrated alert thresholds (`configs/config.yaml` & `DECISIONS.md`):**
  - *Critical:* `data_stale_days > 10`, `quarantine_rate > 0.02`, upstream `schema_change`, `shadow_pr_auc < 0.8 * test_pr_auc`, or `two_consecutive_b0_losses`.
  - *Warning:* `drift_share > 0.8` (calibrated upward from `0.3` on the 54-month 2017–2021 replay so normal seasonal/age shifts do not cause chronic false alarms), `score_psi > 0.2`, or `lift_at_10 < 1.3`.

---

## Quickstart

### 1. Prerequisites and Token
- Install Docker Desktop (or Engine + Compose), Git, `make`, and `uv` (on Windows, run inside **WSL2 Ubuntu** with `libgomp1` installed: `sudo apt install -y make libgomp1`).
- Create a free Socrata app token on `data.cityofchicago.org` -> **Developer Settings**, then copy `.env.example` to `.env`:
  ```bash
  cp .env.example .env
  # Edit .env and set SOCRATA_APP_TOKEN=<your_token>
  ```

### 2. Setup, Full Ingest, and End-to-End Pipeline
```bash
make setup
make mlflow          # starts MLflow 3.x UI on http://localhost:5000
make ingest-full     # pulls full dataset + writes data/processed/inspections.parquet
make validate
make features
make train
make evaluate
make promote         # promotes @challenger -> @champion and exports artifacts/champion/
```
Or run the incremental pipeline in one command after initial full ingest: `make pipeline`.

### 3. Serve the API in Docker
```bash
make docker-build
make up
```

Verify readiness, model lineage, ranked schedules, and single-establishment scoring:
```bash
curl -s http://localhost:8000/ready
curl -s http://localhost:8000/model-info
curl -s "http://localhost:8000/rank?date=2026-12-10&k=30&explore=0.1"
curl -s -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{"license": 2002759, "date": "2026-12-10"}'
```

---

## CI/CD and Leakage Gate

- **CI (`.github/workflows/ci.yml`):** Runs `ruff check`, `ruff format --check`, `pytest --cov=inspectfirst --cov-fail-under=70`, an isolated fixture smoke pipeline (`scripts/ci_smoke.py`), committed champion model-gate verification (`tests/unit/test_model_gate.py`), and a non-push Docker build on PRs.
  - **Leakage gate verification:** Temporarily changing `h.insp_dt < r.as_of_dt` to `h.insp_dt <= r.as_of_dt` in `src/inspectfirst/features/build.py` immediately fails `tests/unit/test_leakage.py` (`test_future_poisoning`, `test_same_day_exclusion`, and `test_target_exclusion`).
- **CD (`.github/workflows/cd.yml`):** On pushes to `main` and `v*` tags, builds and pushes `ghcr.io/<owner>/inspectfirst` tagged with `sha-<sha>` and `latest`.
- **Nightly Monitoring (`.github/workflows/nightly.yml`):** Runs at `17 1 * * *` UTC (and `workflow_dispatch`), caches `data/processed/`, runs incremental ingest + validate + `score` + `monitor`, uploads monitoring artifacts, commits `history.csv` + `top_k.csv` to the `monitoring-data` branch, and deduplicates alert issues under label `monitoring-alert` via `gh`.

---

## 10-Minute Demo Script

1. **Data integrity (`1 min`):** Run `uv run inspectfirst validate --input tests/fixtures/corrupted_batch.parquet` to show Pandera rejecting invalid outcomes and future dates with exit code `1` and quarantine reasons.
2. **Leakage protection (`1 min`):** Inspect `src/inspectfirst/features/build.py` (`h.insp_dt < r.as_of_dt`) and run `uv run pytest tests/unit/test_leakage.py`.
3. **MLflow lineage (`2 min`):** Open `http://localhost:5000` (`make mlflow`) to show `B0`, `B1`, `M1`, and `M2` runs, `snapshot_hash`, calibration curve, slice CSV, and `@champion` alias.
4. **Live API & explanations (`3 min`):** Run `make up`, hit `/ready`, `/model-info`, `/rank?date=<tomorrow>&k=30&explore=0.1` (showing calibrated scores, `exploration` tags, and 3 plain-English LightGBM reasons), and inspect `logs/predictions.jsonl`.
5. **Monitoring & 2017–2021 replay (`3 min`):** Run `uv run inspectfirst monitor --simulate-alert`, open `reports/monitoring/index.html`, and walk through `reports/replay/replay_report.html` showing frozen vs. retrain-on-alert across 2018-07 and 2020-03.

---

## Repository Map

```text
.
├── configs/                 # config.yaml (all thresholds/windows/grids) & ci.yaml
├── src/inspectfirst/
│   ├── data/                # Socrata SODA 2.1 client, cleaning, Pandera schemas & validation
│   ├── features/            # Shared DuckDB point-in-time feature builder (build.py)
│   ├── models/              # Baselines B0/B1, LogReg, LightGBM, calibration, replay, MLflow, export
│   ├── serve/               # Candidate pool, reason codes, FastAPI app, batch CLI scorer
│   ├── monitor/             # Evidently 0.7.x drift, score PSI, shadow eval, alerts, HTML index
│   └── replay/              # 2017-2021 frozen vs retrain-on-alert simulation
├── scripts/                 # eda.py, capture_fixture.py, ci_smoke.py, render_results.py
├── artifacts/champion/      # Committed slim deployable bundle (model.txt, calibrator, metadata, ref)
├── tests/                   # Unit, leakage, API TestClient, model gate, & e2e fixture tests
├── docker/Dockerfile        # Multi-stage serving-only image (< 700 MB)
├── docker-compose.yml       # api (:8000) + mlflow (:5000)
├── MODEL_CARD.md            # Intended use, ethics, slices, caveats
└── RUNBOOK.md               # Alert playbooks, promotion/rollback, rebuild, token rotation
```

---

## Limitations and Roadmap

- **Limitations:** Relies on non-public CDPH scheduling approximated by `B0`; assumes time-invariance during slot-reassignment replay; treats license changes on ownership transfer as new establishments; excludes unvisited/zero-history sites.
- **Roadmap (Phase 8 Stretch):** NOAA/Open-Meteo 3-day temperature feature (`tmax_3d_mean`), pre/post-2018 violation-code mapping, GitHub Pages hosting for `reports/monitoring/index.html`, and DVC remote snapshots.

---

## Data Attribution

Inspection data is sourced from the **City of Chicago Data Portal** — [Food Inspections (`4ijn-s7e5`)](https://data.cityofchicago.org/Health-Human-Services/Food-Inspections/4ijn-s7e5), provided by the Chicago Department of Public Health.
