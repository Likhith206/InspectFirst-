"""Unit tests for Phase 1: Socrata client (mocked), cleaning, schemas, and validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pandas as pd
import pytest
import requests
from typer.testing import CliRunner

from inspectfirst.cli import app
from inspectfirst.config import BBoxConfig, Settings, SocrataConfig
from inspectfirst.data.clean import clean_inspections, compute_snapshot_hash, normalize_text
from inspectfirst.data.ingest import run_ingest
from inspectfirst.data.socrata import EXPECTED_FIELDS, SchemaMismatchError, SocrataClient
from inspectfirst.data.validate import validate_dataframe
from tests.fixtures.micro_history import make_micro_history


class _FakeResponse:
    """Minimal mock requests.Response for unit testing without network calls."""

    def __init__(self, status_code: int, payload: Any) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> Any:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)


def test_socrata_paging_and_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    """SocrataClient retries on 429/503 and pages until fewer than page_size rows."""
    monkeypatch.setattr("inspectfirst.data.socrata.time.sleep", lambda _: None)

    page1 = [
        {"inspection_id": "1", "dba_name": "A", "results": "Pass"},
        {"inspection_id": "2", "dba_name": "B", "results": "Fail"},
    ]
    page2 = [{"inspection_id": "3", "dba_name": "C", "results": "Pass"}]

    session = MagicMock(spec=requests.Session)
    session.headers = {}
    session.get.side_effect = [
        _FakeResponse(429, {}),
        _FakeResponse(503, {}),
        _FakeResponse(200, page1),
        _FakeResponse(200, page2),
    ]

    client = SocrataClient(
        SocrataConfig(page_size=2, max_retries=4, timeout_s=5),
        app_token="tok_test",
        session=session,
    )
    df = client.fetch_rows(include_community_area=False)
    assert len(df) == 3
    assert df["inspection_id"].tolist() == ["1", "2", "3"]
    assert session.get.call_count == 4


def test_socrata_assert_schema_fails_on_missing_field() -> None:
    """assert_schema raises SchemaMismatchError when an expected field is absent."""
    session = MagicMock(spec=requests.Session)
    session.headers = {}
    cols = [{"fieldName": name} for name in EXPECTED_FIELDS if name != "results"]
    session.get.return_value = _FakeResponse(200, cols)

    client = SocrataClient(SocrataConfig(), app_token="", session=session)
    with pytest.raises(SchemaMismatchError):
        client.assert_schema()


def test_cleaning_dedup_and_flags() -> None:
    """clean_inspections deduplicates inspection_id and flags license/date/type quirks."""
    raw = pd.DataFrame(
        [
            {
                "inspection_id": "10",
                "license_": "500",
                "inspection_date": "2024-05-01T00:00:00.000",
                "inspection_type": "  Canvass  ",
                "facility_type": "Restaurant ",
                "results": "Pass",
                "risk": "Risk 1 (High)",
                "latitude": "41.88",
                "longitude": "-87.63",
                "zip": "60601.0",
                "_pulled_at": "2024-05-02T00:00:00Z",
            },
            {
                "inspection_id": "10",
                "license_": "500",
                "inspection_date": "2024-05-01T00:00:00.000",
                "inspection_type": "Canvass",
                "facility_type": "Restaurant",
                "results": "Fail",
                "risk": "Risk 1 (High)",
                "latitude": "41.88",
                "longitude": "-87.63",
                "zip": "60601",
                "_pulled_at": "2024-05-03T00:00:00Z",
            },
            {
                "inspection_id": "11",
                "license_": "500",
                "inspection_date": "2024-05-01T00:00:00.000",
                "inspection_type": "CANVASS",
                "facility_type": "Restaurant",
                "results": "Pass",
                "risk": "Risk 1 (High)",
                "latitude": "41.88",
                "longitude": "-87.63",
                "zip": "60601",
                "_pulled_at": "2024-05-03T00:00:00Z",
            },
            {
                "inspection_id": "12",
                "license_": "0",
                "inspection_date": "2024-05-02T00:00:00.000",
                "inspection_type": "License",
                "facility_type": "Grocery Store",
                "results": "Pass",
                "risk": "Risk 2 (Medium)",
                "latitude": "40.0",
                "longitude": "-87.63",
                "zip": "60601",
                "_pulled_at": "2024-05-03T00:00:00Z",
            },
        ]
    )

    cleaned, stats = clean_inspections(raw, bbox=BBoxConfig())
    assert stats["raw_rows"] == 4
    assert stats["duplicates_removed"] == 1
    assert len(cleaned) == 3
    row10 = cleaned.loc[cleaned["inspection_id"] == 10].iloc[0]
    assert row10["results"] == "Fail"
    assert row10["zip"] == "60601"
    assert bool(row10["is_dup_license_date_type"]) is True
    row12 = cleaned.loc[cleaned["inspection_id"] == 12].iloc[0]
    assert bool(row12["is_missing_or_zero_license"]) is True
    assert bool(row12["is_outside_bbox"]) is True
    assert normalize_text("  Canvass   Re-Inspection ") == "canvass re-inspection"


def test_snapshot_hash_order_invariant() -> None:
    """Snapshot hash is deterministic regardless of row ordering and handles NA values."""
    df1 = make_micro_history()
    df1.loc[df1.index[0], "license_"] = pd.NA
    df1.loc[df1.index[1], "inspection_type"] = None
    df2 = df1.sample(frac=1.0, random_state=7).reset_index(drop=True)
    assert compute_snapshot_hash(df1) == compute_snapshot_hash(df2)


def test_validate_quarantines_corrupted_rows(tmp_path: Path) -> None:
    """Invalid results and future dates are quarantined with reasons and fail validation."""
    cfg = Settings()
    cfg.paths.data_dir = tmp_path / "data"
    cfg.paths.reports_dir = tmp_path / "reports"

    df = make_micro_history().copy()
    bad = df.iloc[[0, 1]].copy()
    bad["inspection_id"] = [9901, 9902]
    bad.loc[bad.index[0], "results"] = "UnknownOutcome"
    bad.loc[bad.index[1], "inspection_date"] = pd.Timestamp("2099-01-01")
    combined = pd.concat([df, bad], ignore_index=True)

    valid_df, rejected_df, result = validate_dataframe(combined, cfg, pull_date="2026-12-11")
    assert not result.passed
    assert len(valid_df) == len(df)
    assert len(rejected_df) == 2
    assert "reason" in rejected_df.columns
    assert Path(result.quarantine_path or "").exists()
    assert Path(result.report_path).exists()


def test_validate_cli_rejects_corrupted_batch_fixture(tmp_path: Path) -> None:
    """CLI `inspectfirst validate --input tests/fixtures/corrupted_batch.parquet` exits non-zero."""
    fixture_path = Path("tests/fixtures/corrupted_batch.parquet")
    if not fixture_path.exists():
        pytest.skip("corrupted_batch.parquet fixture not yet generated")
    import yaml

    tmp_cfg = tmp_path / "cfg.yaml"
    tmp_cfg.write_text(
        yaml.safe_dump(
            {
                "paths": {
                    "data_dir": str(tmp_path / "data"),
                    "reports_dir": str(tmp_path / "reports"),
                    "artifacts_dir": str(tmp_path / "artifacts"),
                    "logs_dir": str(tmp_path / "logs"),
                }
            }
        ),
        encoding="utf-8",
    )
    runner = CliRunner()
    result = runner.invoke(
        app, ["validate", "--input", str(fixture_path), "--config", str(tmp_cfg)]
    )
    assert result.exit_code != 0
    assert "FAILED" in result.output


def test_ingest_upsert_preserves_first_seen_at(tmp_path: Path) -> None:
    """Incremental ingest preserves first_seen_at for existing inspection_ids."""
    cfg = Settings()
    cfg.paths.data_dir = tmp_path / "data"
    cfg.paths.reports_dir = tmp_path / "reports"
    cfg.validation.min_rows_trailing_window = 1

    mock_client = MagicMock(spec=SocrataClient)
    mock_client.assert_schema.return_value = (list(EXPECTED_FIELDS), True)
    mock_client.probe_system_fields.return_value = {
        "has_created_at": True,
        "created_at_varies": False,
        "distinct_created_at": 1,
    }

    batch1 = make_micro_history().iloc[:4].copy()
    batch1["inspection_date"] = batch1["inspection_date"].dt.strftime("%Y-%m-%dT00:00:00")
    mock_client.fetch_count.return_value = len(batch1)
    mock_client.fetch_rows.return_value = batch1

    m1 = run_ingest(cfg, full=True, client=mock_client)
    assert m1["processed_rows"] == 4
    first_df = pd.read_parquet(cfg.paths.data_dir / "processed" / "inspections.parquet")
    orig_first_seen = dict(zip(first_df["inspection_id"], first_df["first_seen_at"], strict=True))

    batch2 = make_micro_history().iloc[3:6].copy()
    batch2["inspection_date"] = batch2["inspection_date"].dt.strftime("%Y-%m-%dT00:00:00")
    mock_client.fetch_count.return_value = len(batch2)
    mock_client.fetch_rows.return_value = batch2

    m2 = run_ingest(cfg, full=False, trailing_days=30, client=mock_client)
    assert m2["processed_rows"] == 6
    second_df = pd.read_parquet(cfg.paths.data_dir / "processed" / "inspections.parquet")
    new_first_seen = dict(zip(second_df["inspection_id"], second_df["first_seen_at"], strict=True))
    assert new_first_seen[104] == orig_first_seen[104]
