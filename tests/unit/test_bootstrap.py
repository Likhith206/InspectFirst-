"""Unit tests for Phase 0 bootstrap: config, logging, and CLI stubs."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from typer.testing import CliRunner

from inspectfirst.cli import app
from inspectfirst.config import Settings, load_config
from inspectfirst.logs import get_logger, setup_logging

EXPECTED_COMMANDS = [
    "ingest",
    "validate",
    "eda",
    "features",
    "train",
    "evaluate",
    "promote",
    "export",
    "score",
    "monitor",
    "replay",
]


def test_load_config_defaults() -> None:
    """Default config loads into typed Settings with expected core keys."""
    cfg = load_config(Path("configs/config.yaml"))
    assert isinstance(cfg, Settings)
    assert cfg.project.name == "inspectfirst"
    assert cfg.project.seed == 42
    assert cfg.socrata.dataset_id == "4ijn-s7e5"
    assert cfg.labels.routine_type == "canvass"
    assert cfg.splits.production_train_start == "2018-07-01"
    assert cfg.promotion.min_gain_over_b0_pr_auc == 0.02


def test_load_config_override_and_flatten() -> None:
    """Override YAML deep-merges cleanly and flatten() yields dotted keys."""
    cfg = load_config(Path("configs/config.yaml"), Path("configs/ci.yaml"))
    assert cfg.splits.validation_months == 3
    assert cfg.splits.test_months == 3
    assert cfg.models.max_rounds == 100
    assert cfg.socrata.page_size == 50000

    flat = cfg.flatten()
    assert flat["project.seed"] == 42
    assert flat["splits.validation_months"] == 3
    assert flat["labels.positive"] == "Fail"


def test_load_config_missing_file_raises(tmp_path: Path) -> None:
    """Loading a missing config file fails loudly."""
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does_not_exist.yaml")


def test_logging_redacts_socrata_token(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Secret redaction filter masks SOCRATA_APP_TOKEN in log records."""
    monkeypatch.setenv("SOCRATA_APP_TOKEN", "super_secret_token_123")
    setup_logging("INFO")
    logger = get_logger("inspectfirst.test_secret")

    with caplog.at_level(logging.INFO):
        logger.info("Sending token %s to endpoint", "super_secret_token_123")

    assert "super_secret_token_123" not in caplog.text
    assert "***REDACTED***" in caplog.text


def test_cli_help_lists_all_commands() -> None:
    """`inspectfirst --help` displays every command specified in the brief."""
    runner = CliRunner()
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in EXPECTED_COMMANDS:
        assert cmd in result.stdout


def test_cli_promote_force_requires_reason() -> None:
    """`inspectfirst promote --force` without `--reason` exits non-zero."""
    runner = CliRunner()
    result = runner.invoke(app, ["promote", "--force"])
    assert result.exit_code == 1
    assert "--force requires --reason" in result.output


def test_cli_subcommands_expose_help() -> None:
    """Every implemented CLI subcommand exposes its --help cleanly."""
    runner = CliRunner()
    for cmd in EXPECTED_COMMANDS:
        result = runner.invoke(app, [cmd, "--help"])
        assert result.exit_code == 0, f"{cmd} --help failed: {result.output}"
