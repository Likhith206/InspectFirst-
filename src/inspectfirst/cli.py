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
    from inspectfirst.models.train import run_training

    cfg = load_config(config, override)
    summary = run_training(cfg)
    typer.echo(
        f"Trained and registered {summary['registered_model']} v{summary['challenger_version']} "
        f"(@challenger). Valid PR-AUC M2={summary['valid_metrics']['M2']['pr_auc']:.4f} "
        f"vs B0={summary['valid_metrics']['B0']['pr_auc']:.4f}"
    )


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
    from inspectfirst.models.evaluate import run_test_evaluation

    cfg = load_config(config, override)
    payload = run_test_evaluation(cfg)
    b0_pr = payload["models"]["B0"]["pr_auc"]
    m2_pr = payload["models"]["M2"]["pr_auc"]
    gain = payload["comparison"]["lgbm_pr_auc_gain_over_b0"]
    typer.echo(
        f"Test evaluation complete: B0 PR-AUC={b0_pr:.4f}, M2 PR-AUC={m2_pr:.4f} "
        f"(gain={gain:+.4f}, meets_bar={payload['comparison']['meets_promotion_bar']})"
    )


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
    from inspectfirst.models.registry import promote_challenger

    cfg = load_config(config)
    report = promote_challenger(cfg, force=force, reason=reason)
    typer.echo(
        f"Promotion {'APPROVED' if report['promoted'] else 'REJECTED'} for "
        f"v{report['challenger_version']} (gate_passed={report['gate_passed']})"
    )
    if not report["promoted"]:
        raise typer.Exit(code=1)


@app.command()
def export(
    config: Annotated[
        Path | None, typer.Option("--config", help="Path to YAML config file.")
    ] = None,
) -> None:
    """Export the @champion model and metadata into artifacts/champion/."""
    from inspectfirst.models.export import export_champion

    cfg = load_config(config)
    res = export_champion(cfg)
    typer.echo(
        f"Exported @champion v{res['model_version']} to {res['output_dir']} ({res['size_mb']} MB)"
    )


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
    from inspectfirst.serve.batch import run_batch_score

    cfg = load_config(config)
    res = run_batch_score(cfg, date=date, k=k, explore=explore)
    typer.echo(
        f"Batch score complete for {res['date']}: ranked={res['returned']}/{res['pool_size']} "
        f"-> {res['output_path']}"
    )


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
    from inspectfirst.monitor.report import run_monitoring

    cfg = load_config(config)
    summary = run_monitoring(cfg, date=date, simulate_alert=simulate_alert)
    drift_info = summary["drift"]
    typer.echo(
        f"Monitoring complete for {summary['date']}: "
        f"alerts={summary['alert_count']} (critical={summary['critical_count']}, "
        f"warning={summary['warning_count']}), drift_share={drift_info['drift_share']:.3f}, "
        f"score_psi={drift_info['score_psi']:.3f}"
    )


@app.command()
def replay(
    config: Annotated[
        Path | None, typer.Option("--config", help="Path to YAML config file.")
    ] = None,
) -> None:
    """Run historical drift replay experiment comparing frozen vs retrain-on-alert."""
    from inspectfirst.replay.run import run_replay

    cfg = load_config(config)
    res = run_replay(cfg)
    typer.echo(
        f"Replay complete: months={res.get('n_months', 'N/A')}, "
        f"report={res.get('report_html', 'reports/replay/replay_report.html')}"
    )


if __name__ == "__main__":
    app()
