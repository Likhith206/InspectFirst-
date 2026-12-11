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
