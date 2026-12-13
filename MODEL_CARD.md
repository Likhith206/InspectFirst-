# InspectFirst Model Card

> **Champion Version:** `v1` (`inspectfirst@champion`) | **Exported:** `2026-12-11T17:02:38Z`  
> **MLflow Run ID:** `1ef4fc8474e84cfe8038e9cb9be49ea7` | **Data Snapshot:** `data_max_date = 2026-12-09` (`snapshot_hash = fc057c5ea1ec...`)

---

## 1. Model Overview

InspectFirst is a binary classification and risk-ranking system built with LightGBM (`model.txt`) and isotonic probability calibration (`calibrator.json`, applied via `numpy.interp` without pickles). It estimates the calibrated probability that an eligible Chicago food establishment will fail its next routine (`canvass`) health inspection.

- **Model type:** Gradient-boosted decision tree (`lightgbm`, binary objective) with post-hoc isotonic regression calibration fit on the validation split.
- **Serving outputs:** Calibrated failure probability in `[0, 1]`, rank ordering within the eligible candidate pool, selection tag (`model` or `exploration`), and the top three positive LightGBM feature contributions (`pred_contrib=True`) rendered as plain-English reason sentences.

---

## 2. Intended Use and Out-of-Scope Uses

### Intended Use
- **Decision support for routine inspection prioritization:** Assisting Chicago Department of Public Health (CDPH) inspectors and schedulers in ordering routine (`canvass`) inspections among establishments due for a visit, so high-risk kitchens are reached sooner within fixed daily inspector capacity.

### Out-of-Scope Uses
- **Punitive enforcement or automated fines:** Scores must never be used to issue citations, penalties, permit suspensions, or fines without an on-site inspection.
- **Replacing inspector judgement or statutory mandates:** The model supplements scheduling; it does not replace inspector discretion, complaint investigations, suspected food-poisoning responses, or mandated re-inspections.
- **Non-Chicago jurisdictions without retraining:** Licensing rules, inspection types, violation codes, and baseline failure rates are specific to Chicago and must not be transferred to other cities without local data ingestion, validation, and retraining.
- **Establishments without prior history:** Modeling and serving exclude establishments with zero prior recorded inspections or invalid/missing licenses (`license_ <= 0`).

---

## 3. Data and Label

### Source & Snapshot
- **Dataset:** City of Chicago Food Inspections (`4ijn-s7e5`) via Socrata SODA 2.1.
- **Processed snapshot (`reports/validation/latest_ingest.json` & `reports/eda/eda.md`):**
  - `319,710` processed inspection records spanning `2010-01-04` to `2026-12-09` (`49,468` unique licenses `> 0`), matching API `count(*) = 319,710` (`0` duplicate `inspection_id` removed, `0` quarantined rows).
  - `snapshot_hash`: `fc057c5ea1ec62fd807e151440d901613c62a92de55caaaf8e3890be0bd17a5c`.
  - `864` rows (`0.27%`) with missing or `<= 0` `license_` are retained in processed data with `is_missing_or_zero_license = True` and excluded from modeling.
  - `2,781` rows (`0.87%`) sharing `(license_, inspection_date, inspection_type_norm)` are flagged with `is_dup_license_date_type = True`.

### Target Framing & Label
- **Routine inspection scope:** `inspection_type_norm == "canvass"` (`164,718` historical rows), strictly excluding `"canvass re-inspection"`, `"complaint"`, and other follow-up types from target rows.
- **Binary label:** `1` if `results == "Fail"`; `0` if `results` in `{"Pass", "Pass w/ Conditions"}`. Non-outcome results (`Out of Business`, `No Entry`, `Not Ready`, `Business Not Located`) are excluded from target rows but retained in prior history for feature computation.
- **Prior-history requirement:** Target routine inspections with zero prior inspections for that `license_` are excluded from modeling (`469` rows dropped during feature generation) to match the serving candidate pool.
- **Label settling window:** `label_settle_days = 14`, setting `data_end = 2026-11-25` (`data_max_date - 14 days`) so late-arriving inspection results are not treated as complete evaluation windows.

### Time-Based Splits (`artifacts/champion/metadata.json` & `reports/metrics/*.json`)
All splits are strictly chronological (no random splits):

| Split | Date Window | Rows | Positives (`Fail`) | Base Fail Rate | Purpose |
| --- | --- | ---: | ---: | ---: | --- |
| **Train** | `2018-07-01` to `2024-10-31` | `44,277` | — | `24.74%` (`0.247432`) | Model training (`20,000` sampled for drift reference) |
| **Validation** | `2024-11-01` to `2025-10-31` | `8,488` | `1,889` | `22.25%` (`0.222549`) | Hyperparameter tuning, early stopping, isotonic calibration |
| **Test** | `2025-11-01` to `2026-10-31` | `6,660` | `1,455` | `21.85%` (`0.218468`) | Held-out final evaluation & promotion gate |

*(Pre-`2018-07-01` records from `2010-01-04` onward are excluded from production training targets to respect the July 2018 FDA Food Code transition, while remaining available in history for point-in-time counts and the 2017–2021 drift replay.)*

---

## 4. Features and Deliberate Exclusions

### Point-in-Time Feature Set (17 Features)
All 17 features are computed in DuckDB via a single shared `build_features` SQL query joining `(license_, as_of_date)` strictly against `h.inspection_date < r.as_of_date` (`<`, never `<=`):

- **Recency & frequency:** `days_since_last_inspection`, `days_since_last_routine`, `prior_inspections`, `prior_routine`, `establishment_age_days`
- **Historical outcomes & violations:** `last_result` (`pass`, `conditions`, `fail`, `other`), `prior_fails`, `prior_fail_rate_smoothed` (`m = 5`, training base fail rate `p = 0.247432`), `days_since_last_fail`, `violations_last`
- **Trailing 365-day activity:** `fails_365d`, `complaints_365d`, `reinspections_365d`
- **Establishment metadata & calendar:** `risk_level` (`1`, `2`, `3`, or `0`), `facility_group` (top 12 training facility types + `other`), `month`, `day_of_week`

Top 5 features in Champion v1 (`reports/metrics/feature_importance.csv`):
- **By LightGBM gain:** `prior_fail_rate_smoothed` (`3801.11`), `violations_last` (`3171.54`), `facility_group` (`906.28`), `days_since_last_routine` (`848.37`), `days_since_last_inspection` (`629.40`).
- **By mean `|pred_contrib|`:** `prior_fail_rate_smoothed` (`0.1918`), `violations_last` (`0.1512`), `last_result` (`0.0485`), `facility_group` (`0.0484`), `days_since_last_routine` (`0.0439`).

### Deliberate Exclusions
- **No inspector identifiers or inspector-cluster features:** Public Socrata records omit inspector IDs, and InspectFirst intentionally avoids any inspector-level proxies to prevent penalizing establishments for inspector assignment variance.
- **No establishment names or street addresses:** `dba_name`, `aka_name`, and `address` are excluded from model inputs (used only for API display).
- **No location identifiers in model features:** `community_area`, `ward`, and `zip` are excluded from the feature matrix and retained solely for post-hoc fairness slice evaluation.
- **No target-inspection leakage:** Target `results`, `violations`, `inspection_type`, and same-day records (`inspection_date == as_of_date`) are strictly excluded.

---

## 5. Evaluation Metrics (Overall and by Slice)

### Held-Out Test Performance (`reports/metrics/test_metrics.json`)
Test window: `2025-11-01` to `2026-10-31` (`n = 6,660`, `1,455` failures, base fail rate `21.85%`):

| Model | PR-AUC | ROC-AUC | Brier | Precision@10% | Lift@10% | Precision@20% | Lift@20% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0 (status-quo proxy)` | `0.2447` | `0.5419` | `—` | `28.08%` | `1.29x` | `25.30%` | `1.16x` |
| `B1 (last-fail heuristic)` | `0.2839` | `0.6054` | `—` | `32.43%` | `1.48x` | `31.01%` | `1.42x` |
| `M1 (Logistic Regression)` | `0.2908` | `0.6229` | `0.1659` | `32.58%` | `1.49x` | `31.53%` | `1.44x` |
| `M2 (LightGBM + Isotonic)` | `0.2909` | `0.6214` | `0.1665` | `33.78%` | `1.55x` | `32.13%` | `1.47x` |

- **Promotion bar:** Champion `M2` beats `B0` on test PR-AUC by `+0.0461` (`0.290867 - 0.244741`), exceeding the required `0.02` minimum gain.
- **Validation reference (`reports/metrics/valid_metrics.json`, `n = 8,488`):** `M2` PR-AUC `0.3319` (`B0 = 0.2557`, `B1 = 0.2803`, `M1 = 0.3246`), Brier `0.1639`, Lift@10% `1.81x`.

### Chicago-Style Capacity Replay on Test (`n_failures = 1,455`)
Within each window, actual routine inspection slots are held fixed and establishments are reordered by score:

| Window | Ordering | Days Sooner Mean | Median | Std | First-Half Fail Share |
| --- | --- | ---: | ---: | ---: | ---: |
| Monthly (`12` windows) | Actual historical order | `0.00` | `0.0` | `0.00` | `51.27%` |
| Monthly (`12` windows) | `B0 (status-quo proxy)` | `0.69` | `0.0` | `12.20` | `54.64%` |
| Monthly (`12` windows) | `B1 (last-fail heuristic)` | `2.26` | `2.0` | `11.80` | `61.92%` |
| Monthly (`12` windows) | `M2 (LightGBM + Isotonic)` | `2.56` | `2.0` | `11.31` | `63.44%` |
| 14-day sensitivity (`26` windows) | Actual historical order | `0.00` | `0.0` | `0.00` | `49.69%` |
| 14-day sensitivity (`26` windows) | `B0 (status-quo proxy)` | `0.35` | `0.0` | `5.25` | `54.71%` |
| 14-day sensitivity (`26` windows) | `B1 (last-fail heuristic)` | `1.00` | `1.0` | `5.25` | `61.79%` |
| 14-day sensitivity (`26` windows) | `M2 (LightGBM + Isotonic)` | `1.15` | `1.0` | `4.97` | `63.23%` |

### Slice Fairness Evaluation (`reports/metrics/slices.csv`)
Evaluated across all `community_area` and `facility_group` slices with `n >= 200` on the test split. Any slice whose Precision@10% diverges from overall Precision@10% (`0.337838`) by more than `50%` relative is flagged (`flagged_gt_50pct`). **Flagged slices: `0` of `8`.**

| Slice Dimension | Slice Value | Rows | Positives | Base Fail Rate | PR-AUC | Precision@10% | Lift@10% | Rel. Diff vs Overall | Flagged (`>50%`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `community_area` | `37` | `624` | `106` | `16.99%` | `0.2651` | `30.65%` | `1.80x` | `9.29%` | `False` |
| `community_area` | `38` | `404` | `118` | `29.21%` | `0.3365` | `30.00%` | `1.03x` | `11.20%` | `False` |
| `community_area` | `29` | `372` | `78` | `20.97%` | `0.3371` | `37.84%` | `1.80x` | `12.00%` | `False` |
| `community_area` | `57` | `291` | `73` | `25.09%` | `0.3651` | `41.38%` | `1.65x` | `22.48%` | `False` |
| `community_area` | `25` | `243` | `71` | `29.22%` | `0.3848` | `50.00%` | `1.71x` | `48.00%` | `False` |
| `facility_group` | `restaurant` | `4,721` | `1,057` | `22.39%` | `0.3040` | `35.59%` | `1.59x` | `5.36%` | `False` |
| `facility_group` | `school` | `765` | `186` | `24.31%` | `0.2856` | `31.58%` | `1.30x` | `6.53%` | `False` |
| `facility_group` | `grocery store` | `382` | `74` | `19.37%` | `0.2485` | `26.32%` | `1.36x` | `22.11%` | `False` |

---

## 6. Ethical Considerations

1. **Selective Labels:** Training and evaluation labels are only observed for establishments that received a routine `canvass` inspection and a Pass/Pass w/ Conditions/Fail outcome. Establishments never scheduled or recorded as `No Entry` / `Out of Business` / `Not Ready` lack observed failure labels, which can bias risk estimates toward previously inspected cohorts.
2. **Inspection Feedback Loops & Exploration Share (`explore`):** Relying purely on top-k model scores concentrates inspections on establishments with prior failures, starving lower-ranked establishments of fresh outcomes and risking confirmation bias if inspectors scrutinize flagged venues more strictly. To mitigate feedback loops, InspectFirst supports a configurable exploration fraction (`--explore`, default `0.1` in batch/nightly scoring and up to `max_explore = 0.5` in `/rank`) that fills `round(k * explore)` slots with a reproducible, date-seeded uniform random sample from the remaining candidate pool, explicitly tagged `selection = "exploration"`. In monitoring, served-list follow-up metrics are explicitly labeled as biased by CDPH's own scheduling.
3. **Neighborhood and Facility Disparities:** Even when `community_area`, `ward`, and `zip` are excluded from model features, correlated operational attributes (`facility_group`, `risk_level`, prior enforcement frequency) produce variance across slices—for example, test Precision@10% ranges from `26.32%` (`grocery store`) to `50.00%` (`community_area = 25`, `48.00%` relative difference from overall). Continuous slice auditing (`slice_min_rows = 200`) is required before promoting any future challenger.
4. **Inspector Effects:** As documented by Kannan, Shapiro, and Bilgic (2019), historical inspection outcomes reflect both establishment sanitation and inspector-level leniency/strictness. InspectFirst removes inspector features from modeling, but residual label noise from unmeasured inspector assignment remains present in historical training targets.

---

## 7. Caveats and Assumptions

- **Time-Invariance Assumption in Replay:** Chicago-style replay metrics assume each failing establishment's outcome would have been identical if inspected on the earlier reassigned date within the monthly or 14-day window. Because real kitchen compliance evolves over time (and variance is substantial, `std = 11.31` days monthly and `4.97` days on the 14-day check), days-sooner estimates are an operational proxy rather than a causal guarantee.
- **July 2018 Food Code Boundary:** On `2018-07-01`, CDPH adopted the 2017 FDA Food Code, shifting violation categories and inspection scoring. In EDA (`reports/eda/eda.md`), routine fail rates shifted from `21.43%` pre-`2018-07-01` (mean `3.02` violations, max `23`) to `24.07%` post-`2018-07-01` (mean `3.49` violations, max `40`). Production training therefore begins at `2018-07-01`.
- **Establishment Identity via `license_`:** Ownership transfers typically generate a new `license_`, resetting establishment history even at the same physical address.
- **Status-Quo Baseline Proxy (`B0`):** CDPH's exact production scheduling logic is non-public; `B0` (`risk_level` priority then `days_since_last_routine` descending) is a documented operational proxy, evaluated alongside actual historical ordering.

---

## 8. Versioning and Lineage

- **System of Record (MLflow 3.x):** Registered under model name `inspectfirst` using MLflow aliases `@champion` and `@challenger` (never legacy stages). Every run records flattened YAML config, `git_sha`, `snapshot_hash`, `data_max_date`, window dates, metrics, calibration plots, and slice evaluations.
- **Deployable Artifact (`artifacts/champion/`):** Committed lightweight bundle (`< 20 MB`) containing `model.txt`, `calibrator.json`, `metadata.json`, and `reference_sample.parquet` (`20,000` training-window rows + calibrated scores for drift monitoring).
- **Lineage Ledger (`artifacts/champion_history.csv`):** Append-only CSV recording `exported_at`, `model_version`, `mlflow_run_id`, `snapshot_hash`, `data_max_date`, `test_pr_auc`, `test_b0_pr_auc`, `test_brier_score`, `test_lift_at_10`, and `git_sha` on every promotion/export.
