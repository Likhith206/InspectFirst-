"""FastAPI application for InspectFirst risk-ranked food inspection serving."""

from __future__ import annotations

import json
import os
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import duckdb
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Response, status

from inspectfirst.config import Settings, load_config
from inspectfirst.logs import get_logger
from inspectfirst.models.predictor import ChampionPredictor
from inspectfirst.serve.pool import (
    RankLRUCache,
    rank_pool,
    register_serving_tables,
    score_single_establishment,
)
from inspectfirst.serve.schemas import (
    HealthResponse,
    ModelInfoResponse,
    RankedEstablishment,
    RankResponse,
    ReadyResponse,
    ScoreRequest,
    ScoreResponse,
)

logger = get_logger(__name__)


@dataclass
class AppState:
    """In-memory runtime state loaded during FastAPI lifespan startup."""

    cfg: Settings
    predictor: ChampionPredictor | None
    history: pd.DataFrame | None
    db_con: duckdb.DuckDBPyConnection | None
    data_min_date: pd.Timestamp | None
    data_max_date: pd.Timestamp | None
    log_dir: Path
    cache: RankLRUCache


def _resolve_inspections_path(cfg: Settings, data_path: Path | None) -> Path:
    if data_path is not None:
        return data_path
    env_data = os.environ.get("DATA_DIR", "").strip()
    if env_data:
        p = Path(env_data)
        if p.is_file():
            return p
        candidate = p / "inspections.parquet"
        if candidate.exists():
            return candidate
        return p / "processed" / "inspections.parquet"
    return cfg.paths.data_dir / "processed" / "inspections.parquet"


def _resolve_model_dir(cfg: Settings, model_dir: Path | None) -> Path:
    if model_dir is not None:
        return model_dir
    env_model = os.environ.get("MODEL_DIR", "").strip()
    if env_model:
        return Path(env_model)
    return cfg.paths.artifacts_dir / "champion"


def _resolve_log_dir(cfg: Settings, log_dir: Path | None) -> Path:
    if log_dir is not None:
        return log_dir
    env_log = os.environ.get("LOG_DIR", "").strip()
    if env_log:
        return Path(env_log)
    return cfg.paths.logs_dir


def _append_prediction_log(
    log_dir: Path,
    *,
    endpoint: str,
    params: dict[str, Any],
    model_version: str,
    predictions: list[dict[str, Any]],
) -> None:
    """Append one JSON line to LOG_DIR/predictions.jsonl."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "predictions.jsonl"
    record = {
        "request_id": str(uuid.uuid4()),
        "timestamp": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "endpoint": endpoint,
        "params": params,
        "model_version": model_version,
        "predictions": predictions,
    }
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def _validate_query_date(date_str: str, state: AppState) -> str:
    """Validate YYYY-MM-DD format and freshness bounds relative to processed data."""
    try:
        dt = pd.Timestamp(datetime.strptime(date_str, "%Y-%m-%d").date())
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Invalid date '{date_str}'; expected YYYY-MM-DD.",
        ) from exc

    if state.data_min_date is not None and dt < state.data_min_date:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Date {date_str} precedes earliest data date {state.data_min_date.date()}.",
        )

    if state.data_max_date is not None:
        stale_limit = state.data_max_date + pd.Timedelta(days=state.cfg.serving.stale_days_allowed)
        if dt > stale_limit:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    f"data too stale: requested date {date_str} is more than "
                    f"{state.cfg.serving.stale_days_allowed} days after data_max_date "
                    f"{state.data_max_date.date()}."
                ),
            )
    return dt.strftime("%Y-%m-%d")


def create_app(
    *,
    cfg: Settings | None = None,
    model_dir: Path | None = None,
    data_path: Path | None = None,
    log_dir: Path | None = None,
) -> FastAPI:
    """Create and configure the InspectFirst FastAPI application."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):  # type: ignore[no-untyped-def]
        resolved_cfg = cfg or load_config()
        resolved_model_dir = _resolve_model_dir(resolved_cfg, model_dir)
        resolved_data_path = _resolve_inspections_path(resolved_cfg, data_path)
        resolved_log_dir = _resolve_log_dir(resolved_cfg, log_dir)

        if not resolved_model_dir.exists():
            raise RuntimeError(
                f"Startup failed: champion model directory not found at {resolved_model_dir}"
            )
        if not resolved_data_path.exists():
            raise RuntimeError(
                f"Startup failed: processed inspections data not found at {resolved_data_path}"
            )

        predictor = ChampionPredictor.from_dir(resolved_model_dir)
        cols = [
            "inspection_id",
            "license_",
            "inspection_date",
            "inspection_type_norm",
            "facility_type",
            "facility_type_norm",
            "risk",
            "results",
            "violations",
            "dba_name",
            "address",
            "zip",
        ]
        history = pd.read_parquet(resolved_data_path, columns=cols)
        history["inspection_date"] = pd.to_datetime(history["inspection_date"])
        if getattr(history["inspection_date"].dt, "tz", None) is not None:
            history["inspection_date"] = history["inspection_date"].dt.tz_localize(None)

        min_dt = history["inspection_date"].min() if not history.empty else None
        max_dt = history["inspection_date"].max() if not history.empty else None
        db_con = duckdb.connect(database=":memory:")
        register_serving_tables(db_con, history)

        application.state.runtime = AppState(
            cfg=resolved_cfg,
            predictor=predictor,
            history=history,
            db_con=db_con,
            data_min_date=min_dt.normalize() if min_dt is not None else None,
            data_max_date=max_dt.normalize() if max_dt is not None else None,
            log_dir=resolved_log_dir,
            cache=RankLRUCache(maxsize=resolved_cfg.serving.cache_size),
        )
        logger.info(
            "API ready: model v%s, %d history rows (data_max_date=%s)",
            predictor.metadata["model_version"],
            len(history),
            max_dt.strftime("%Y-%m-%d") if max_dt is not None else "none",
        )
        try:
            yield
        finally:
            db_con.close()

    application = FastAPI(
        title="InspectFirst API",
        description="Risk-ranked Chicago food inspection prioritization service.",
        version="0.1.0",
        lifespan=lifespan,
    )

    def _require_ready() -> AppState:
        state: AppState | None = getattr(application.state, "runtime", None)
        if state is None or state.predictor is None or state.history is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Service not ready: model or data not loaded.",
            )
        return state

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @application.get("/ready", response_model=ReadyResponse)
    def ready(response: Response) -> ReadyResponse | dict[str, Any]:
        state: AppState | None = getattr(application.state, "runtime", None)
        if state is None or state.predictor is None or state.history is None:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
            return ReadyResponse(ready=False, model_version="none", data_rows=0)
        return ReadyResponse(
            ready=True,
            model_version=str(state.predictor.metadata["model_version"]),
            data_rows=int(len(state.history)),
        )

    @application.get("/model-info", response_model=ModelInfoResponse)
    def model_info() -> ModelInfoResponse:
        state = _require_ready()
        meta = state.predictor.metadata  # type: ignore[union-attr]
        return ModelInfoResponse(
            model_version=str(meta["model_version"]),
            created_at=str(meta["created_at"]),
            windows=dict(meta["windows"]),
            data_max_date=str(meta["data_max_date"]),
            snapshot_hash=str(meta["snapshot_hash"]),
            test_metrics=dict(meta["metrics"]["test"]),
            feature_names=list(meta["feature_names"]),
        )

    @application.get("/rank", response_model=RankResponse)
    def rank(
        date: Annotated[str, Query(..., description="Ranking date YYYY-MM-DD")],
        k: Annotated[int, Query(description="Number of establishments to return")] = 50,
        explore: Annotated[float, Query(description="Exploration share in [0, max_explore]")] = 0.0,
    ) -> RankResponse:
        state = _require_ready()
        if k < 1 or k > state.cfg.serving.max_k:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"k must be between 1 and {state.cfg.serving.max_k}.",
            )
        if explore < 0.0 or explore > state.cfg.serving.max_explore:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"explore must be between 0.0 and {state.cfg.serving.max_explore}.",
            )

        norm_date = _validate_query_date(date, state)
        cache_key = (norm_date, int(k), round(float(explore), 6))
        cached = state.cache.get(cache_key)
        if cached is not None:
            items_raw, pool_size = cached
        else:
            items_raw, pool_size = rank_pool(
                state.history,  # type: ignore[arg-type]
                state.predictor,  # type: ignore[arg-type]
                state.cfg,
                as_of_date=norm_date,
                k=k,
                explore=explore,
                con=state.db_con,
            )
            state.cache.put(cache_key, (items_raw, pool_size))

        model_ver = str(state.predictor.metadata["model_version"])  # type: ignore[union-attr]
        _append_prediction_log(
            state.log_dir,
            endpoint="/rank",
            params={"date": norm_date, "k": int(k), "explore": float(explore)},
            model_version=model_ver,
            predictions=[
                {
                    "license": it["license"],
                    "score": it["score"],
                    "rank": it["rank"],
                    "selection": it["selection"],
                }
                for it in items_raw
            ],
        )

        return RankResponse(
            date=norm_date,
            k=int(k),
            explore=float(explore),
            pool_size=int(pool_size),
            model_version=model_ver,
            items=[RankedEstablishment(**it) for it in items_raw],
        )

    @application.post("/score", response_model=ScoreResponse)
    def score_one(req: ScoreRequest) -> ScoreResponse:
        state = _require_ready()
        norm_date = _validate_query_date(req.date, state)
        res = score_single_establishment(
            state.history,  # type: ignore[arg-type]
            state.predictor,  # type: ignore[arg-type]
            license_id=req.license,
            as_of_date=norm_date,
            con=state.db_con,
        )
        if res is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown license {req.license} or no prior history before {norm_date}.",
            )

        _append_prediction_log(
            state.log_dir,
            endpoint="/score",
            params={"license": req.license, "date": norm_date},
            model_version=res["model_version"],
            predictions=[
                {
                    "license": res["license"],
                    "score": res["score"],
                    "rank": None,
                    "selection": "single",
                }
            ],
        )
        return ScoreResponse(**res)

    return application


app = create_app()
