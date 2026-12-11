# InspectFirst

Risk-ranked Chicago food inspection prioritization system.

> Work in progress — see [PROGRESS.md](PROGRESS.md) for current phase status.

## Features (Point-in-Time)

Every feature is computed in DuckDB via a single shared `build_features` function joining target requests `(license_, as_of_date)` strictly against prior history (`inspection_date < as_of_date`). No inspector, establishment name, address, or target-inspection attributes are used.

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

<!-- RESULTS:START -->
<!-- RESULTS:END -->
