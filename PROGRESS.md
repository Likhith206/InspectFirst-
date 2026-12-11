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
