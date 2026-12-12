"""Pydantic v2 request and response schemas for the InspectFirst FastAPI service."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Liveness probe response."""

    status: str = "ok"


class ReadyResponse(BaseModel):
    """Readiness probe response."""

    ready: bool
    model_version: str
    data_rows: int


class ModelInfoResponse(BaseModel):
    """Lineage, training windows, and test metrics for the loaded champion model."""

    model_version: str
    created_at: str
    windows: dict[str, Any]
    data_max_date: str
    snapshot_hash: str
    test_metrics: dict[str, Any]
    feature_names: list[str]


class RankedEstablishment(BaseModel):
    """Single establishment entry in a ranked inspection schedule."""

    license: int
    dba_name: str | None = None
    address: str | None = None
    zip: str | None = None
    facility_type: str | None = None
    risk: str | None = None
    score: float
    rank: int
    selection: str
    reasons: list[str]


class RankResponse(BaseModel):
    """Response payload for GET /rank."""

    date: str
    k: int
    explore: float
    pool_size: int
    model_version: str
    items: list[RankedEstablishment]


class ScoreRequest(BaseModel):
    """Request body for POST /score."""

    license: int = Field(..., gt=0)
    date: str


class ScoreResponse(BaseModel):
    """Response payload for POST /score."""

    license: int
    date: str
    dba_name: str | None = None
    address: str | None = None
    zip: str | None = None
    facility_type: str | None = None
    risk: str | None = None
    score: float
    reasons: list[str]
    model_version: str
