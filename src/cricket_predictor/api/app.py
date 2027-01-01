"""FastAPI application (Milestone 7).

Endpoints (all under /api, same origin as the frontend):

- GET  /api/healthz            liveness + model version
- GET  /api/metadata           teams/players/venues/seasons for pickers
- POST /api/predict/next-ball  next-ball outcome distribution
- POST /api/simulate           innings + next-over Monte Carlo distributions
- GET  /api/whatif/matches     historical match browser (bundle v4)
- GET  /api/whatif/matches/{id} innings timelines for branch picking
- POST /api/whatif/parse       rule-based NL edit parsing (confirmation)
- POST /api/whatif/simulate    paired counterfactual simulation (CRN)
- GET  /api/model-report       validation metrics, calibration, limitations
- POST /api/client-errors      browser error reports, written to the log

No auth in v1: rate limiting lives at Caddy (server-edge), simulation
count is capped, and simulations run one at a time in-process. The
built frontend is served from CRICKET_STATIC_DIR when present, with
SPA fallback; /api/* never falls back to HTML.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field, field_validator, model_validator

from cricket_predictor.api.bundle import BundleError
from cricket_predictor.api.report_data import MODEL_VERSION
from cricket_predictor.api.service import MAX_SIMS, MIN_SIMS, PredictorService
from cricket_predictor.competitions import format_of
from cricket_predictor.live import (
    LiveFeedService,
    live_enabled,
    live_predictions,
    make_live_service,
)
from cricket_predictor.logs import configure_logging, log_event, request_id

logger = logging.getLogger("cricket_predictor.api")

SIM_TIMEOUT_SECONDS = float(os.environ.get("CRICKET_SIM_TIMEOUT_SECONDS", "120"))
# A request slower than this is logged as a warning.
SLOW_REQUEST_MS = float(os.environ.get("CRICKET_SLOW_REQUEST_MS", "15000"))
# /api/client-errors is public: cap what one process will log per minute.
CLIENT_ERRORS_PER_MINUTE = 30


class InningsTotal(BaseModel):
    """Completed innings total for multi-day states (Milestone 13)."""

    team: str
    runs: int = Field(ge=0, le=1200)
    wickets: int = Field(default=10, ge=0, le=10)
    legal_balls: int = Field(default=0, ge=0, le=3000)


class OdiWeatherInput(BaseModel):
    """Optional ODI morning weather (Milestone 14; future UI use).

    Keys are the 18 match-level weather columns; absent/manual requests
    omit it and the model median-imputes with disclosure in the
    response ``weather`` block.
    """

    values: dict[str, float] = Field(default_factory=dict)

    @field_validator("values")
    @classmethod
    def _known_columns(cls, values: dict[str, float]) -> dict[str, float]:
        from cricket_predictor.enrichment.weather import ODI_MATCH_WEATHER_COLUMNS

        unknown = sorted(set(values) - set(ODI_MATCH_WEATHER_COLUMNS))
        if unknown:
            raise ValueError(f"unknown ODI weather columns: {unknown}")
        return values


class BatterFigures(BaseModel):
    player_id: str
    runs: int = Field(default=0, ge=0, le=500)
    balls: int = Field(default=0, ge=0, le=900)


class BowlerFigures(BaseModel):
    player_id: str
    legal_balls: int = Field(default=0, ge=0, le=900)
    runs_conceded: int = Field(default=0, ge=0, le=600)
    wickets: int = Field(default=0, ge=0, le=20)


class NextBallRequest(BaseModel):
    competition: str = "ipl"
    batting_team: str
    bowling_team: str
    striker_id: str
    non_striker_id: str
    bowler_id: str
    venue_id: str | None = None
    innings_number: int = Field(default=1, ge=1, le=4)
    over: int = Field(default=0, ge=0, le=300)
    ball_in_over: int = Field(default=0, ge=0, le=5)
    score: int = Field(default=0, ge=0, le=1200)
    wickets: int = Field(default=0, ge=0, le=9)
    target_runs: int | None = Field(default=None, ge=1, le=1300)
    innings_overs: float | None = Field(default=None, ge=5, le=50)
    striker_runs: int = Field(default=0, ge=0, le=500)
    striker_balls: int = Field(default=0, ge=0, le=900)
    non_striker_runs: int = Field(default=0, ge=0, le=500)
    non_striker_balls: int = Field(default=0, ge=0, le=900)
    partnership_runs: int = Field(default=0, ge=0, le=800)
    partnership_balls: int = Field(default=0, ge=0, le=1200)
    bowler_legal_balls: int = Field(default=0, ge=0, le=900)
    bowler_runs_conceded: int = Field(default=0, ge=0, le=600)
    bowler_wickets: int = Field(default=0, ge=0, le=20)
    innings_totals: list[InningsTotal] = Field(default_factory=list, max_length=3)
    match_legal_balls_before_innings: int | None = Field(default=None, ge=0, le=4000)
    # Milestone 14 remaining-resource inputs; absent = estimated XI
    # (bundle squad, xi_known flag 0), matching masked training.
    batting_order: list[str] = Field(default_factory=list, max_length=11)
    bowling_xi: list[str] = Field(default_factory=list, max_length=11)
    dismissed_batter_ids: list[str] = Field(default_factory=list, max_length=10)
    bowler_figures: list[BowlerFigures] = Field(default_factory=list, max_length=11)
    match_date: str | None = None
    weather: dict[str, float] | None = None

    @field_validator("weather")
    @classmethod
    def _validate_weather(cls, values: dict[str, float] | None) -> dict[str, float] | None:
        return OdiWeatherInput(values=values).values if values is not None else None

    @model_validator(mode="after")
    def _check_state(self) -> NextBallRequest:
        if self.striker_id == self.non_striker_id:
            raise ValueError("striker and non-striker must differ")
        if format_of(self.competition) == "TEST":
            if len(self.innings_totals) != self.innings_number - 1:
                raise ValueError(
                    "innings_totals must list every completed innings "
                    f"({self.innings_number - 1} expected for innings {self.innings_number})"
                )
        elif self.innings_number == 2 and self.target_runs is None and not self.innings_totals:
            raise ValueError("target_runs is required for a chase (innings 2)")
        if self.target_runs is not None and self.score >= self.target_runs:
            raise ValueError("score has already reached the target")
        return self


class SimulateRequest(BaseModel):
    competition: str = "ipl"
    batting_team: str
    bowling_team: str
    batting_order: list[str] = Field(min_length=2, max_length=11)
    bowling_pool: list[str] = Field(min_length=2, max_length=11)
    venue_id: str | None = None
    innings_number: int = Field(default=1, ge=1, le=4)
    over: int = Field(default=0, ge=0, le=300)
    ball_in_over: int = Field(default=0, ge=0, le=5)
    score: int = Field(default=0, ge=0, le=1200)
    wickets: int = Field(default=0, ge=0, le=9)
    target_runs: int | None = Field(default=None, ge=1, le=1300)
    innings_overs: float | None = Field(default=None, ge=5, le=50)
    striker_id: str | None = None
    non_striker_id: str | None = None
    current_bowler_id: str | None = None
    previous_bowler_id: str | None = None
    batter_figures: list[BatterFigures] = Field(default_factory=list)
    bowler_figures: list[BowlerFigures] = Field(default_factory=list)
    innings_totals: list[InningsTotal] = Field(default_factory=list, max_length=3)
    match_legal_balls_before_innings: int | None = Field(default=None, ge=0, le=4000)
    other_batting_order: list[str] = Field(default_factory=list, max_length=11)
    other_bowling_pool: list[str] = Field(default_factory=list, max_length=11)
    bowling_xi: list[str] = Field(default_factory=list, max_length=11)
    other_bowling_xi: list[str] = Field(default_factory=list, max_length=11)
    dismissed_batter_ids: list[str] = Field(default_factory=list, max_length=10)
    match_date: str | None = None
    weather: dict[str, float] | None = None
    n_sims: int = Field(default=2000, ge=MIN_SIMS, le=MAX_SIMS)

    @field_validator("weather")
    @classmethod
    def _validate_weather(cls, values: dict[str, float] | None) -> dict[str, float] | None:
        return OdiWeatherInput(values=values).values if values is not None else None

    seed: int = Field(default=42, ge=0, le=2**31 - 1)

    @model_validator(mode="after")
    def _check_state(self) -> SimulateRequest:
        if len(set(self.batting_order)) != len(self.batting_order):
            raise ValueError("batting_order contains duplicates")
        if len(set(self.bowling_pool)) != len(self.bowling_pool):
            raise ValueError("bowling_pool contains duplicates")
        if format_of(self.competition) == "TEST":
            if len(self.innings_totals) != self.innings_number - 1:
                raise ValueError(
                    "innings_totals must list every completed innings "
                    f"({self.innings_number - 1} expected for innings {self.innings_number})"
                )
        elif self.innings_number == 2 and self.target_runs is None and not self.innings_totals:
            raise ValueError("target_runs is required for a chase (innings 2)")
        if self.target_runs is not None and self.score >= self.target_runs:
            raise ValueError("score has already reached the target")
        for label, player_id in (
            ("striker_id", self.striker_id),
            ("non_striker_id", self.non_striker_id),
        ):
            if player_id is not None and player_id not in self.batting_order:
                raise ValueError(f"{label} must be in batting_order")
        if self.striker_id and self.striker_id == self.non_striker_id:
            raise ValueError("striker and non-striker must differ")
        for label, bowler_id in (
            ("current_bowler_id", self.current_bowler_id),
            ("previous_bowler_id", self.previous_bowler_id),
        ):
            if bowler_id is not None and bowler_id not in self.bowling_pool:
                raise ValueError(f"{label} must be in bowling_pool")
        return self


class WhatIfParseRequest(BaseModel):
    match_id: str
    innings: int = Field(default=1, ge=1, le=2)
    branch_index: int = Field(default=0, ge=0, le=700)
    text: str = Field(min_length=1, max_length=300)


class WhatIfSimulateRequest(BaseModel):
    match_id: str
    innings: int = Field(default=1, ge=1, le=2)
    branch_index: int = Field(default=0, ge=0, le=700)
    edit: dict[str, Any]
    n_sims: int = Field(default=2000, ge=MIN_SIMS, le=MAX_SIMS)
    seed: int = Field(default=20261228, ge=0, le=2**31 - 1)


class ClientErrorReport(BaseModel):
    kind: Literal["error", "unhandled_rejection"]
    message: str = Field(min_length=1, max_length=500)
    source: str = Field(default="", max_length=300)
    stack: str = Field(default="", max_length=4000)
    screen: str = Field(default="", max_length=40)


def create_app(
    service: PredictorService | None = None,
    static_dir: str | Path | None = None,
    live_service: LiveFeedService | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        # In production CRICKET_BUNDLE_DIR is set: load eagerly so the
        # container healthcheck only passes once predictions can be
        # served. A bad bundle fails startup loudly instead of 503s.
        if service is None and os.environ.get("CRICKET_BUNDLE_DIR"):
            await asyncio.to_thread(get_service)
        log_event(logger, logging.INFO, "app.started", "web app ready")
        yield
        log_event(logger, logging.INFO, "app.stopped", "web app shutting down")

    app = FastAPI(title="Cricket Predictor", version=MODEL_VERSION, lifespan=lifespan)
    # Same-origin in production (Caddy -> this container). CORS is only
    # for local frontend development against a separately-run API.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    state: dict[str, Any] = {"service": service, "load_error": None}
    live = live_service if live_service is not None else make_live_service()

    def get_service() -> PredictorService:
        if state["service"] is None:
            if state["load_error"] is not None:
                raise HTTPException(status_code=503, detail=str(state["load_error"]))
            bundle_dir = os.environ.get("CRICKET_BUNDLE_DIR", "artifacts/serving-bundle")
            try:
                state["service"] = PredictorService(bundle_dir)
            except Exception as exc:
                log_event(
                    logger,
                    logging.ERROR,
                    "bundle.load_failed",
                    "serving bundle failed to load; predictions are unavailable",
                    exc_info=exc,
                    bundle_dir=bundle_dir,
                )
                if not isinstance(exc, (BundleError, FileNotFoundError, ValueError)):
                    raise
                state["load_error"] = exc
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        return state["service"]

    def rejected(operation: str, exc: Exception) -> None:
        # The simulator reports its own faults as ValueError too, so a 422
        # is not always the visitor's mistake: keep the reason.
        log_event(
            logger,
            logging.WARNING,
            "request.rejected",
            "request passed validation but was refused",
            operation=operation,
            error_type=type(exc).__name__,
            error=str(exc),
        )

    def timed_out(operation: str) -> None:
        log_event(
            logger,
            logging.ERROR,
            "sim.timeout",
            "simulation timed out; its thread keeps running and holds the queue",
            operation=operation,
            timeout_seconds=SIM_TIMEOUT_SECONDS,
        )

    @app.middleware("http")
    async def log_requests(request: Request, call_next: Any) -> Any:
        started = time.perf_counter()
        token = request_id.set(uuid.uuid4().hex[:16])
        status = 499  # stays only if the request is cancelled
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = request_id.get() or ""
            return response
        except Exception as exc:
            status = 500
            log_event(
                logger,
                logging.ERROR,
                "http.unhandled_exception",
                "request failed with an unhandled exception",
                exc_info=exc,
                method=request.method,
                path=request.url.path,
            )
            raise
        finally:
            duration_ms = round((time.perf_counter() - started) * 1000, 1)
            slow = duration_ms >= SLOW_REQUEST_MS
            level = logging.INFO
            if status >= 500:
                level = logging.ERROR
            elif slow:
                level = logging.WARNING
            elif request.url.path == "/api/healthz":
                level = logging.DEBUG  # polled every 30 seconds
            log_event(
                logger,
                level,
                "http.request",
                f"{request.method} {request.url.path} {status} {duration_ms}ms",
                method=request.method,
                path=request.url.path,
                # The template groups /api/live/matches/<id> as one route.
                route=getattr(request.scope.get("route"), "path", None),
                status=status,
                duration_ms=duration_ms,
                slow=slow,
            )
            request_id.reset(token)

    @app.get("/api/healthz")
    async def healthz() -> dict[str, Any]:
        loaded = state["service"] is not None
        return {
            "status": "ok" if loaded or state["load_error"] is None else "degraded",
            "model_version": (state["service"].model_version if loaded else MODEL_VERSION),
            "bundle_loaded": loaded,
        }

    @app.get("/api/metadata")
    async def metadata() -> dict[str, Any]:
        return await asyncio.to_thread(lambda: get_service().metadata)

    @app.post("/api/predict/next-ball")
    async def next_ball(request: NextBallRequest) -> dict[str, Any]:
        service = get_service()
        try:
            return await asyncio.to_thread(service.next_ball, request.model_dump())
        except ValueError as exc:
            rejected("next_ball", exc)
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/simulate")
    async def simulate(request: SimulateRequest) -> dict[str, Any]:
        service = get_service()
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(service.simulate_innings, request.model_dump()),
                timeout=SIM_TIMEOUT_SECONDS,
            )
        except TimeoutError as exc:
            timed_out("simulate")
            raise HTTPException(
                status_code=503,
                detail="Simulation timed out; try fewer simulations.",
            ) from exc
        except ValueError as exc:
            rejected("simulate", exc)
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/live/matches")
    async def live_matches() -> dict[str, Any]:
        if not live_enabled():
            return {"available": False, "error": "Live feed disabled.", "data": None}
        payload = await asyncio.to_thread(live.list_matches)
        # Intersect with the served bundle: an older (v2 IPL-only) bundle
        # must not badge non-IPL matches as prediction-available.
        if state["service"] is not None and payload.get("data"):
            supported = state["service"].supported_competitions
            for match in payload["data"] if isinstance(payload["data"], list) else []:
                cid = match.get("competition_id")
                if match.get("predictions_available") and cid not in supported:
                    match["predictions_available"] = False
                    match["predictions_reason"] = (
                        "Predictions are not available for this competition in the served bundle."
                    )
        return payload

    @app.get("/api/live/matches/{match_id}")
    async def live_match(match_id: str) -> dict[str, Any]:
        if not live_enabled():
            return {"available": False, "error": "Live feed disabled.", "data": None}
        payload = await asyncio.to_thread(live.get_match, match_id)
        match = payload.get("data")
        if payload.get("available") and match and match.get("predictions_available"):
            # Predictions reuse the predictor/simulator caches keyed by
            # exact state, so visitors viewing the same state share the
            # compute; next-ball uses its own predictor instance and
            # never blocks behind the simulation lock.
            try:
                predictor = get_service()
                payload["predictions"] = await asyncio.wait_for(
                    asyncio.to_thread(live_predictions, predictor, match),
                    timeout=SIM_TIMEOUT_SECONDS,
                )
            except (HTTPException, TimeoutError, ValueError) as exc:
                detail = getattr(exc, "detail", None) or str(exc) or "prediction failed"
                payload["predictions"] = {"available": False, "reason": str(detail)}
                if isinstance(exc, TimeoutError):
                    timed_out("live_predictions")
                log_event(
                    logger,
                    logging.ERROR,
                    "live.prediction_failed",
                    "a supported live match could not be predicted",
                    exc_info=exc,
                    match_id=match_id,
                    competition=match.get("competition_id"),
                    reason=str(detail),
                )
            else:
                if not payload["predictions"].get("available"):
                    log_event(
                        logger,
                        logging.INFO,
                        "live.prediction_unavailable",
                        "no prediction for the current live state",
                        match_id=match_id,
                        competition=match.get("competition_id"),
                        reason=payload["predictions"].get("reason"),
                    )
        elif match:
            payload["predictions"] = {
                "available": False,
                "reason": match.get("predictions_reason", ""),
            }
        return payload

    @app.get("/api/whatif/matches")
    async def whatif_matches(
        format: str | None = None,
        competition: str | None = None,
        team: str | None = None,
        year: int | None = None,
        q: str | None = None,
        limit: int = 30,
        offset: int = 0,
    ) -> dict[str, Any]:
        service = get_service()
        try:
            return await asyncio.to_thread(
                lambda: service.whatif_search(
                    format=format,
                    competition=competition,
                    team=team,
                    year=year,
                    query=q,
                    limit=limit,
                    offset=offset,
                )
            )
        except LookupError as exc:
            rejected("whatif_search", exc)
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/api/whatif/matches/{match_id}")
    async def whatif_match(match_id: str) -> dict[str, Any]:
        service = get_service()
        try:
            return await asyncio.to_thread(service.whatif_detail, match_id)
        except LookupError as exc:
            rejected("whatif_detail", exc)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            rejected("whatif_detail", exc)
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/whatif/parse")
    async def whatif_parse(request: WhatIfParseRequest) -> dict[str, Any]:
        service = get_service()
        try:
            return await asyncio.to_thread(service.whatif_parse, request.model_dump())
        except LookupError as exc:
            rejected("whatif_parse", exc)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            rejected("whatif_parse", exc)
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/whatif/simulate")
    async def whatif_simulate(request: WhatIfSimulateRequest) -> dict[str, Any]:
        service = get_service()
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(service.whatif_simulate, request.model_dump()),
                timeout=SIM_TIMEOUT_SECONDS,
            )
        except TimeoutError as exc:
            timed_out("whatif_simulate")
            raise HTTPException(
                status_code=503,
                detail="What-if simulation timed out; try fewer simulations.",
            ) from exc
        except LookupError as exc:
            rejected("whatif_simulate", exc)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            rejected("whatif_simulate", exc)
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/model-report")
    async def model_report() -> dict[str, Any]:
        try:
            return get_service().model_report()
        except HTTPException:
            return _report_without_bundle()

    client_errors = {"minute": 0, "count": 0}

    @app.post("/api/client-errors", status_code=204)
    async def client_error(report: ClientErrorReport) -> Response:
        minute = int(time.monotonic() // 60)
        if client_errors["minute"] != minute:
            client_errors.update(minute=minute, count=0)
        client_errors["count"] += 1
        if client_errors["count"] <= CLIENT_ERRORS_PER_MINUTE:
            log_event(
                logger,
                logging.WARNING,
                "client.error",
                "a visitor's browser reported an error",
                kind=report.kind,
                client_message=report.message,
                source=report.source,
                client_stack=report.stack,
                screen=report.screen,
            )
        return Response(status_code=204)

    @app.exception_handler(404)
    async def not_found(request: Request, exc: Any) -> JSONResponse:
        return JSONResponse(
            status_code=404, content={"detail": f"No such route: {request.url.path}"}
        )

    static = Path(static_dir or os.environ.get("CRICKET_STATIC_DIR", "frontend/dist"))
    if static.is_dir():
        index = static / "index.html"

        @app.get("/{path:path}")
        async def spa(path: str) -> FileResponse:
            if path.startswith("api/"):
                raise HTTPException(status_code=404, detail=f"No such route: /{path}")
            candidate = (static / path).resolve()
            if candidate.is_file() and static.resolve() in candidate.parents:
                return FileResponse(candidate)
            return FileResponse(index)

    return app


def _report_without_bundle() -> dict[str, Any]:
    from cricket_predictor.api.report_data import MODEL_REPORT

    return MODEL_REPORT


# ASGI entry point for uvicorn: cricket_predictor.api.app:app
configure_logging("cricket-api")
app = create_app()
