# InspectFirst Operational Runbook

This runbook covers alert triage, model retraining/promotion/rollback, full data rebuilds, secret rotation, and GitHub Actions scheduled-workflow operations for InspectFirst.

---

## 1. Monitoring & Alert Playbooks

Monitoring runs nightly via `.github/workflows/nightly.yml` (`uv run inspectfirst monitor --date <YYYY-MM-DD>`) and writes outputs to `reports/monitoring/<date>/` (`alerts.json`, drift reports, and `top_k.csv`) plus `reports/monitoring/history.csv` and `reports/monitoring/index.html`.

To verify alert wiring end-to-end without waiting for a real incident:

```bash
uv run inspectfirst monitor --date "$(date -u +%Y-%m-%d)" --simulate-alert
```

### Critical Alerts

#### `data_stale_days`
- **Config key & threshold:** `monitoring.alerts.data_stale_days: 10` (days between monitoring date `D` and `data_max_date`).
- **Meaning:** Processed inspection data is more than `10` days behind the monitoring date (`D - data_max_date > 10`).
- **Likely causes:**
  1. City of Chicago Socrata dataset `4ijn-s7e5` stopped publishing updates or experienced an upstream outage.
  2. Nightly `ingest` failed, fell back to an outdated `actions/cache` snapshot, or hit Socrata rate limits due to an expired/missing `SOCRATA_APP_TOKEN`.
  3. Scheduled workflow was auto-disabled after 60 days of repository inactivity (see Section 5).
- **First checks:**
  - Inspect `reports/validation/latest_ingest.json` (`data_max_date`, `pulled_at_utc`).
  - Check Socrata portal freshness directly: `curl -s "https://data.cityofchicago.org/api/views/4ijn-s7e5" | jq '.rowsUpdatedAt'`.
  - Review the latest **Nightly Monitoring** GitHub Actions logs for ingest errors or cache misses.
- **Remediation:**
  - If Socrata was transiently unavailable or token throttled, verify/rotate `SOCRATA_APP_TOKEN` (Section 4) and re-run `nightly.yml` via `workflow_dispatch`.
  - Note: `/rank` rejects requests more than `serving.stale_days_allowed` (`30` days) past `data_max_date` with HTTP `422`. If Socrata has a prolonged holiday/maintenance pause > 10 days, verify portal status before adjusting thresholds in `configs/config.yaml` and documenting in `DECISIONS.md`.

#### `quarantine_rate`
- **Config key & threshold:** `monitoring.alerts.quarantine_rate: 0.02` (2% of rows in latest pull rejected by Pandera schema).
- **Meaning:** More than `2%` of incoming records failed `inspectfirst validate` schema/domain checks.
- **Likely causes:**
  1. New categorical value introduced upstream (e.g., an unseen `results` or `risk` string).
  2. Corrupted batch, out-of-range coordinates (`chicago_bbox`), future `inspection_date`, or `inspection_id <= 0`.
- **First checks:**
  - Inspect `reports/validation/latest_validation.json` (`quarantine_rate`, `reasons_summary`).
  - Read `data/quarantine/pull_date=<YYYY-MM-DD>/rejected.parquet` to inspect offending rows and `reason` values.
- **Remediation:**
  - If upstream added a legitimate new categorical value or changed formatting, update `src/inspectfirst/data/schemas.py` / `clean.py`, add a unit test, document the data change in `DECISIONS.md`, and run `make validate`.
  - If upstream published bad rows temporarily, keep quarantine isolation active until corrected on Socrata, then re-run `uv run inspectfirst ingest --trailing-days 30` and `uv run inspectfirst validate`.

#### `schema_change`
- **Config key & threshold:** Runtime assertion against `https://data.cityofchicago.org/api/views/4ijn-s7e5/columns.json` in `src/inspectfirst/data/socrata.py`.
- **Meaning:** Expected Socrata column names or computed region fields (`:@computed_region_vrxf_vc4k`, etc.) changed or disappeared upstream.
- **Likely causes:**
  1. City of Chicago renamed, removed, or restructured columns on dataset `4ijn-s7e5`.
  2. Computed community-area region field ID changed.
- **First checks:**
  - Inspect the failing `ingest` or `monitor` stack trace for `SchemaMismatchError`.
  - Fetch current schema: `curl -s "https://data.cityofchicago.org/api/views/4ijn-s7e5/columns.json" | jq '.[].fieldName'`.
- **Remediation:**
  - Update column mappings in `src/inspectfirst/data/socrata.py`, `clean.py`, and `schemas.py` to match the live `columns.json`, record the breaking change in `DECISIONS.md`, update fixtures/tests, and run `make lint test`.

#### `pr_auc_ratio_critical`
- **Config key & threshold:** `monitoring.alerts.pr_auc_ratio_critical: 0.8` (shadow PR-AUC < `0.8 * champion_test_pr_auc`).
- **Meaning:** On the 30-day delayed-label shadow window (`[D - 14 - 30, D - 14]`), Champion PR-AUC dropped below `80%` of its recorded held-out test PR-AUC (`0.290867`, i.e., `< 0.2327` for Champion v1).
- **Likely causes:**
  1. Sudden regime shift in inspection outcomes, policy changes, or seasonal/macro disruption (similar to July 2018 or March 2020).
  2. Small sample size or class-balance spike/drop in the 30-day shadow window.
  3. Feature pipeline regression or corrupted upstream values (e.g., missing `violations` text).
- **First checks:**
  - Check `reports/monitoring/<date>/` metrics: shadow row count, base fail rate, `B0` shadow PR-AUC, and Evidently drift JSON.
  - Check `reports/monitoring/history.csv` to see whether the drop is a single-window blip or a multi-day trend.
- **Remediation:**
  - If caused by sustained concept/regime drift and verified across > 1 window, trigger a full retrain + evaluation + promotion cycle (Section 2).
  - If caused by a recent bad champion deployment, roll back immediately (Section 2.3).

#### `two_consecutive_b0_losses`
- **Config key & threshold:** Champion PR-AUC < `B0` PR-AUC on the shadow window for `2` consecutive monitoring runs.
- **Meaning:** The ML model failed to outperform the simple `B0` status-quo heuristic (`risk_level` + `days_since_last_routine`) on two consecutive shadow evaluations.
- **Likely causes:**
  1. Severe concept drift rendering historical failure patterns stale.
  2. Missing or degraded feature inputs in recent Socrata pulls (e.g., `results` or `violations` formatting shifts).
- **First checks:**
  - Compare `champion` vs `B0` PR-AUC and `lift_at_10` across the last 5+ rows of `reports/monitoring/history.csv`.
  - Inspect recent `data/processed/inspections.parquet` rows for anomalous nulls in `violations`, `risk`, or `results`.
- **Remediation:**
  - Verify data integrity first (`make validate`). If data is clean, retrain a challenger on fresh data (`make features train evaluate`) and run `make promote` only if the challenger passes the promotion gate against `B0` (`+0.02` PR-AUC) and existing champion tolerances. If an emergency model downgrade or hotfix is required, roll back to a prior stable image/commit.

---

### Warning Alerts

#### `drift_share_warning`
- **Config key & threshold:** `monitoring.alerts.drift_share_warning: 0.8` (share of features flagged as drifted by Evidently `DataDriftPreset` > `80%`, calibrated from `0.3` on the 2017–2021 replay in `DECISIONS.md`).
- **Meaning:** More than `80%` of point-in-time features in recent routine inspections (or today's candidate pool) shifted distribution relative to `artifacts/champion/reference_sample.parquet`.
- **Likely causes:**
  1. Seasonal shift (`month`), inspection backlog catch-up (`days_since_last_routine`), or post-policy change in `violations_last`.
  2. Changes in candidate facility mix (`facility_group`, `risk_level`).
- **First checks:**
  - Open the Evidently HTML/JSON drift report under `reports/monitoring/<date>/` to identify which specific features drifted and by how much.
  - Check whether performance (`pr_auc_ratio_critical`, `lift_top10_warning`) also degraded—covariate drift without performance loss may not require immediate retraining.
- **Remediation:**
  - Monitor closely in subsequent runs; if accompanied by `pr_auc_ratio_critical` or `lift_top10_warning`, retrain and evaluate a challenger (Section 2).

#### `score_psi_warning`
- **Config key & threshold:** `monitoring.alerts.score_psi_warning: 0.2` (Population Stability Index of calibrated scores > `0.2` across 10 reference quantile bins).
- **Meaning:** The distribution of predicted risk probabilities shifted noticeably compared with the training reference sample.
- **Likely causes:**
  1. Upstream covariate drift in high-leverage features (`prior_fail_rate_smoothed`, `violations_last`, `days_since_last_routine`).
  2. Candidate pool eligibility shift (e.g., burst of renewals or overdue `Risk 1` venues).
- **First checks:**
  - Inspect mean predicted score and bin counts in `reports/monitoring/<date>/` and `history.csv`.
  - Cross-check calibration/Brier score on the shadow window.
- **Remediation:**
  - If score drift persists alongside calibration degradation (rising Brier score) or PR-AUC drop, retrain and recalibrate isotonic thresholds on a newer validation window (Section 2).

#### `lift_top10_warning`
- **Config key & threshold:** `monitoring.alerts.lift_top10_warning: 1.3` (top-10% shadow lift < `1.3x`).
- **Meaning:** Precision in the top decile of model scores dropped below `1.3x` the shadow window's base fail rate.
- **Likely causes:**
  1. Top-ranked high-risk establishments are passing more frequently (e.g., remediation after prior enforcement) or noise in a small 30-day window.
  2. Calibration/ranking staleness.
- **First checks:**
  - Check shadow sample size (`n_rows`, `n_positives`), base fail rate, and `B0` lift@10% in `reports/monitoring/<date>/`.
- **Remediation:**
  - Track over 3–5 runs; if lift stays below `1.3x` while `B0` holds steady or wins, initiate retraining (Section 2).

---

## 2. Model Lifecycle: Retrain, Evaluate, Promote, and Roll Back

### 2.1 Retrain & Evaluate
Ensure the local MLflow tracking server is running and data is fresh:

```bash
make mlflow          # starts MLflow at http://localhost:5000 (docker compose up -d mlflow)
make ingest validate # refresh processed data
make features        # rebuild data/features/training.parquet
make train           # fits B0, B1, M1, M2; logs to MLflow; registers @challenger
make evaluate        # writes reports/metrics/test_metrics.json, slices.csv, plots
```

Review `reports/metrics/test_metrics.json`, `reports/metrics/slices.csv` (confirm `flagged_gt_50pct` is acceptable), and `reports/metrics/calibration_curve.png` before promoting.

### 2.2 Promote & Export
Apply the automated promotion gate (`challenger` vs `B0` and current `@champion`):

```bash
make promote         # promotes @challenger -> @champion and runs export if gate passes
# If export needs to be re-run standalone:
make export
```

Emergency override (use only with documented justification—automatically appends an entry to `DECISIONS.md`):

```bash
uv run inspectfirst promote --force --reason "Explain operational justification here"
```

After export updates `artifacts/champion/` and `artifacts/champion_history.csv`:

```bash
uv run pytest tests/unit/test_model_gate.py
uv run python scripts/render_results.py
git add artifacts/champion artifacts/champion_history.csv README.md
git commit -m "chore(model): promote champion v<N>"
git push origin main
```

Pushing to `main` triggers `.github/workflows/cd.yml` to build and push `ghcr.io/<owner>/inspectfirst:sha-<sha>` and `:latest`.

### 2.3 Roll Back a Bad Champion
Two rollback paths are supported:

1. **Git revert (rebuilds and publishes previous champion image via CD):**
   ```bash
   git log --oneline -- artifacts/champion/
   git revert <bad_commit_sha>
   git push origin main
   ```
   `cd.yml` will build a new image containing the reverted `artifacts/champion/` bundle and update `:latest`. (Optionally restore the `@champion` alias in MLflow to the prior version via the MLflow UI or `MlflowClient.set_registered_model_alias("inspectfirst", "champion", "<prev_version>")`.)

2. **Immediate GHCR image tag rollback (fastest production recovery, zero rebuild wait):**
   ```bash
   # Identify the previous known-good sha tag from GitHub Packages / git log
   docker pull ghcr.io/<owner>/inspectfirst:sha-<previous_good_sha>
   docker tag ghcr.io/<owner>/inspectfirst:sha-<previous_good_sha> inspectfirst:local
   docker compose up -d --no-build api
   ```
   Verify `/ready` returns HTTP `200` and `/model-info` reports the expected prior `model_version` and `git_sha`.

---

## 3. Rebuilding All Data from Scratch

Use this procedure if `data/processed/inspections.parquet` is missing, corrupted, or needs a clean full re-pull after schema/cleaning updates:

```bash
# Optional: back up or remove corrupted local data directories first
rm -rf data/raw data/processed data/quarantine data/features data/predictions

# Full rebuild from Socrata + validation + point-in-time feature table
make ingest-full validate features
```

Verify outputs:
- `reports/validation/latest_ingest.json` (`raw_rows == api_count`, `validation_passed: true`)
- `reports/validation/latest_validation.json` (`passed: true`)
- `data/features/feature_metadata.json` (expected split counts and `data_max_date`)

If GitHub Actions' `data/processed/` cache is corrupted, delete the `Linux-processed-*` cache entries in the GitHub repository **Actions -> Caches** UI so the next `nightly.yml` run falls back cleanly to `uv run inspectfirst ingest --full`.

---

## 4. Rotating `SOCRATA_APP_TOKEN`

1. Sign in to `data.cityofchicago.org`, open **Developer Settings**, create a new App Token, and revoke the old one after verifying the new token works.
2. **Local environment (`.env` — never commit `.env`):**
   ```bash
   # Update SOCRATA_APP_TOKEN=<new_token> in .env
   uv run inspectfirst ingest --trailing-days 1
   ```
3. **GitHub Actions secret:**
   - Via GitHub CLI:
     ```bash
     gh secret set SOCRATA_APP_TOKEN
     ```
   - Or via GitHub Web UI: **Settings -> Secrets and variables -> Actions -> `SOCRATA_APP_TOKEN` -> Update**.
4. Trigger `.github/workflows/nightly.yml` via **Actions -> Nightly Monitoring -> Run workflow** (`workflow_dispatch`) and confirm the ingest step succeeds.

---

## 5. GitHub Actions Scheduled-Workflow Caveats

- **Default branch only:** GitHub Actions scheduled `cron` triggers (`.github/workflows/nightly.yml` at `17 1 * * *` UTC) **only run from the repository's default branch (`main`)**. Editing the schedule on a feature branch will not trigger nightly runs until merged to `main`.
- **60-day inactivity auto-disable on public repositories:** GitHub automatically disables scheduled workflows in public repositories after **60 days without repository activity** (commits/pushes to the repo). Note that commits pushed by `GITHUB_TOKEN` to `monitoring-data` do **not** always count as user activity to keep schedules alive.
  - **How to re-enable:** Open the repository on GitHub -> **Actions** tab -> select **Nightly Monitoring** in the left sidebar -> click **Enable workflow** (and optionally run **Run workflow** manually to catch up immediately).
- **Branch & issue behavior:** Nightly commits go solely to the orphan `monitoring-data` branch (`reports/monitoring/history.csv` and `reports/monitoring/<date>/top_k.csv`) so `main` stays clean. Alert issues use the `monitoring-alert` label and deduplicate by rule name against open issues—close resolved alert issues so future recurrences open fresh tickets rather than commenting on stale threads.
