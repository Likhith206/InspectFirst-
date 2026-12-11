"""Typer CLI entry point for InspectFirst.

Heavy modules (MLflow, scikit-learn, Evidently, matplotlib, Pandera, requests) are
imported lazily inside each command so lightweight commands such as `score` run in
the slim serving image without training dependencies installed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from inspectfirst.config import load_config
from inspectfirst.logs import get_logger

app = typer.Typer(
    name="inspectfirst",
    help="Risk-ranked Chicago food inspection prioritization CLI.",
    no_args_is_help=True,
)


def _not_implemented(command_name: str) -> None:
    """Raise a clean CLI exit for commands scheduled in later phases."""
    logger = get_logger("inspectfirst.cli")
    logger.warning("Command '%s' is not yet implemented.", command_name)
    typer.echo(f"Command '{command_name}' is stubbed and will be implemented in a later phase.")
    raise typer.Exit(code=2)


@app.command()
def ingest(
    full: Annotated[
        bool, typer.Option("--full", help="Pull the complete dataset from Socrata.")
    ] = False,
    trailing_days: Annotated[
        int | None,
        typer.Option("--trailing-days", help="Override trailing days window for incremental pull."),
    ] = None,
    config: Annotated[
        Path | None, typer.Option("--config", help="Path to YAML config file.")
    ] = None,
) -> None:
    """Pull inspection records from Socrata, write raw Parquet, and upsert processed table."""
    from inspectfirst.data.ingest import run_ingest

    cfg = load_config(config)
    manifest = run_ingest(cfg, full=full, trailing_days=trailing_days)
    typer.echo(
        f"Ingest complete: raw={manifest['raw_rows']} api_count={manifest['api_count']} "
        f"processed={manifest['processed_rows']} quarantined={manifest['quarantined_rows']}"
    )


@app.command()
def validate(
    input_path: Annotated[
        Path | None, typer.Option("--input", help="Path to a specific Parquet file to validate.")
    ] = None,
    config: Annotated[
        Path | None, typer.Option("--config", help="Path to YAML config file.")
    ] = None,
) -> None:
    """Validate the latest pull or a given file and quarantine invalid rows."""
    from inspectfirst.data.validate import validate_file

    cfg = load_config(config)
    result = validate_file(cfg, input_path=input_path)
    typer.echo(
        f"Validation {'PASSED' if result.passed else 'FAILED'}: "
        f"valid={result.valid_rows}/{result.total_rows} "
        f"quarantined={result.quarantined_rows} ({result.quarantine_rate:.2%})"
    )
    if result.reasons_summary:
        for reason, count in result.reasons_summary.items():
            typer.echo(f"  - {reason}: {count}")
    if not result.passed:
        raise typer.Exit(code=1)


@app.command()
def eda(
    config: Annotated[
        Path | None, typer.Option("--config", help="Path to YAML config file.")
    ] = None,
) -> None:
    """Generate the exploratory data analysis report under reports/eda/."""
    import importlib.util

    script_path = Path("scripts/eda.py")
    spec = importlib.util.spec_from_file_location("inspectfirst_eda", script_path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"EDA script not found: {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg = load_config(config)
    eda_md = module.generate_eda_report(cfg)
    typer.echo(f"EDA report written to {eda_md}")


@app.command()
def features(
    config: Annotated[
        Path | None, typer.Option("--config", help="Path to YAML config file.")
    ] = None,
    override: Annotated[
        Path | None, typer.Option("--override", help="Optional override YAML.")
    ] = None,
) -> None:
    """Build point-in-time training features with labels and time-based splits."""
    from inspectfirst.features.build import build_training_dataset

    cfg = load_config(config, override)
    meta = build_training_dataset(cfg)
    typer.echo(
        f"Features built in {meta['elapsed_seconds']}s: total={meta['total_rows']} "
        f"(dropped_no_history={meta['dropped_no_prior_history']}) splits={meta['split_counts']}"
    )


@app.command()
def train(
    config: Annotated[
        Path | None, typer.Option("--config", help="Path to YAML config file.")
    ] = None,
    override: Annotated[
        Path | None, typer.Option("--override", help="Optional override YAML.")
    ] = None,
) -> None:
    """Fit baselines and models, select on validation, log to MLflow, register @challenger."""
    _ = load_config(config, override)
    _not_implemented("train")


@app.command()
def evaluate(
    config: Annotated[
        Path | None, typer.Option("--config", help="Path to YAML config file.")
    ] = None,
    override: Annotated[
        Path | None, typer.Option("--override", help="Optional override YAML.")
    ] = None,
) -> None:
    """Compute test metrics, replay metrics, slices, and calibration plots."""
    _ = load_config(config, override)
    _not_implemented("evaluate")


@app.command()
def promote(
    force: Annotated[bool, typer.Option("--force", help="Force promotion bypassing gate.")] = False,
    reason: Annotated[
        str | None, typer.Option("--reason", help="Justification required when --force is set.")
    ] = None,
    config: Annotated[
        Path | None, typer.Option("--config", help="Path to YAML config file.")
    ] = None,
) -> None:
    """Evaluate challenger against champion and promote if gate passes."""
    if force and not reason:
        typer.echo("Error: --force requires --reason.", err=True)
        raise typer.Exit(code=1)
    _ = load_config(config)
    _not_implemented("promote")


@app.command()
def export(
    config: Annotated[
        Path | None, typer.Option("--config", help="Path to YAML config file.")
    ] = None,
) -> None:
    """Export the @champion model and metadata into artifacts/champion/."""
    _ = load_config(config)
    _not_implemented("export")


@app.command()
def score(
    date: Annotated[str, typer.Option(..., "--date", help="Ranking date in YYYY-MM-DD format.")],
    k: Annotated[int, typer.Option("--k", help="Number of establishments to rank.")] = 100,
    explore: Annotated[
        float, typer.Option("--explore", help="Fraction of slots for exploration.")
    ] = 0.0,
    config: Annotated[
        Path | None, typer.Option("--config", help="Path to YAML config file.")
    ] = None,
) -> None:
    """Run batch risk ranking for the given date and write Parquet output."""
    _ = load_config(config)
    _ = (date, k, explore)
    _not_implemented("score")


@app.command()
def monitor(
    date: Annotated[
        str | None, typer.Option("--date", help="Monitoring date (YYYY-MM-DD).")
    ] = None,
    simulate_alert: Annotated[
        bool,
        typer.Option("--simulate-alert", help="Emit a synthetic alert for end-to-end testing."),
    ] = False,
    config: Annotated[
        Path | None, typer.Option("--config", help="Path to YAML config file.")
    ] = None,
) -> None:
    """Run data health, drift, and delayed-label performance monitoring."""
    _ = load_config(config)
    _ = (date, simulate_alert)
    _not_implemented("monitor")


@app.command()
def replay(
    config: Annotated[
        Path | None, typer.Option("--config", help="Path to YAML config file.")
    ] = None,
) -> None:
    """Run historical drift replay experiment comparing frozen vs retrain-on-alert."""
    _ = load_config(config)
    _not_implemented("replay")


if __name__ == "__main__":
    app()
