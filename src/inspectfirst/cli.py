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
    _ = load_config(config)
    _ = (full, trailing_days)
    _not_implemented("ingest")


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
    _ = load_config(config)
    _ = input_path
    _not_implemented("validate")


@app.command()
def eda(
    config: Annotated[
        Path | None, typer.Option("--config", help="Path to YAML config file.")
    ] = None,
) -> None:
    """Generate the exploratory data analysis report under reports/eda/."""
    _ = load_config(config)
    _not_implemented("eda")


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
    _ = load_config(config, override)
    _not_implemented("features")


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
