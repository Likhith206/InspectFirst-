"""Integration tests for the FastAPI serving application using TestClient."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from inspectfirst.config import Settings
from inspectfirst.serve.app import create_app


@pytest.fixture()
def api_client(tmp_path: Path) -> tuple[TestClient, Path, str]:
    champ_dir = Path("artifacts/champion")
    fixture = Path("tests/fixtures/inspections_sample.parquet")
    if not (champ_dir / "model.txt").exists() or not fixture.exists():
        pytest.skip("champion artifacts or sample fixture not present")

    hist = pd.read_parquet(fixture)
    max_dt = pd.to_datetime(hist["inspection_date"]).max()
    tomorrow = (max_dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    log_dir = tmp_path / "logs"
    app = create_app(
        cfg=Settings(),
        model_dir=champ_dir,
        data_path=fixture,
        log_dir=log_dir,
    )
    with TestClient(app) as client:
        yield client, log_dir, tomorrow


def test_health_ready_and_model_info(api_client: tuple[TestClient, Path, str]) -> None:
    """/health, /ready, and /model-info return expected status and lineage metadata."""
    client, _, _ = api_client

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json() == {"status": "ok"}

    r_ready = client.get("/ready")
    assert r_ready.status_code == 200
    assert r_ready.json()["ready"] is True
    assert r_ready.json()["data_rows"] > 0

    r_info = client.get("/model-info")
    assert r_info.status_code == 200
    body = r_info.json()
    assert "model_version" in body
    assert "snapshot_hash" in body
    assert len(body["feature_names"]) == 17


def test_rank_and_score_and_prediction_log(api_client: tuple[TestClient, Path, str]) -> None:
    """/rank and /score return calibrated scores, 3 reasons, exploration, and log JSONL."""
    client, log_dir, tomorrow = api_client

    r_rank = client.get(f"/rank?date={tomorrow}&k=20&explore=0.2")
    assert r_rank.status_code == 200
    payload = r_rank.json()
    assert len(payload["items"]) > 0
    assert len(payload["items"]) <= 20

    selections = {item["selection"] for item in payload["items"]}
    assert "model" in selections
    assert "exploration" in selections

    first_item = payload["items"][0]
    assert len(first_item["reasons"]) == 3
    assert 0.0 <= first_item["score"] <= 1.0

    # /score for known license
    r_score = client.post("/score", json={"license": first_item["license"], "date": tomorrow})
    assert r_score.status_code == 200
    score_body = r_score.json()
    assert score_body["license"] == first_item["license"]
    assert len(score_body["reasons"]) == 3

    # /score for unknown license -> 404
    r_404 = client.post("/score", json={"license": 999999999, "date": tomorrow})
    assert r_404.status_code == 404

    # Staleness check -> 422
    r_stale = client.get("/rank?date=2099-01-01&k=10")
    assert r_stale.status_code == 422
    assert "data too stale" in r_stale.json()["detail"]

    # Invalid k -> 422
    r_bad_k = client.get(f"/rank?date={tomorrow}&k=9999")
    assert r_bad_k.status_code == 422

    # Prediction log written
    log_file = log_dir / "predictions.jsonl"
    assert log_file.exists()
    lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[0]["endpoint"] == "/rank"
    assert lines[1]["endpoint"] == "/score"
