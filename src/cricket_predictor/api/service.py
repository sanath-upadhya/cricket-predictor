"""Prediction service behind the FastAPI app (Milestone 7).

Loads a serving bundle (see ``api.bundle``) once at startup: the
Milestone 4 neural ensemble, prior-match snapshot provider as of the
end of 2025, the simulator event table and picker metadata. The 2026
season is sealed and absent from the bundle by construction.

Concurrency: the feature assembler inside each predictor is mutable,
so predictions are serialised per predictor. Next-ball and simulation
use separate predictor instances (sharing model weights) so a long
simulation never blocks a next-ball request; simulations themselves
run one at a time. Small bounded caches keyed by the exact request
make repeated identical calls cheap.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from cricket_predictor.api.bundle import check_bundle
from cricket_predictor.api.report_data import MODEL_REPORT, MODEL_VERSION
from cricket_predictor.evaluation.metrics import OUTCOME_CLASSES
from cricket_predictor.logs import log_event
from cricket_predictor.simulator.dp import chase_win_probability_exact, warm_branch_cache
from cricket_predictor.simulator.engine import (
    EventTable,
    InitialState,
    InningsContext,
    SimulationState,
    batter_summary,
    bowler_summary,
    innings_summary,
    simulate,
    summarise_distribution,
)
from cricket_predictor.simulator.particle_filter import FactorPredictor, adjust_probabilities
from cricket_predictor.simulator.predictors import NeuralEnsemblePredictor
from cricket_predictor.simulator.snapshots import SnapshotBundle

logger = logging.getLogger("cricket_predictor.api.service")

SNAPSHOT_AS_OF = date(2026, 1, 1)  # snapshots include all of 2025, nothing later
DEFAULT_SIMS = 2000
MAX_SIMS = 5000
MIN_SIMS = 100

_OUTCOME_RUNS = {
    "0": 0,
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "wicket": 0,
    "wide": 1,
    "no_ball": 1,
}


def _sanitised_weather(raw: Any) -> dict[str, float] | None:
    """Validated ODI weather dict from a request, or None (median path)."""
    if not isinstance(raw, dict) or not raw:
        return None
    from cricket_predictor.enrichment.weather import ODI_MATCH_WEATHER_COLUMNS

    weather: dict[str, float] = {}
    for column in ODI_MATCH_WEATHER_COLUMNS:
        value = raw.get(column)
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        if number != number or number in (float("inf"), float("-inf")):
            return None
        weather[column] = number
    if weather.get("wx_available", 1.0) <= 0 or len(weather) < 2:
        return None
    weather.setdefault("wx_available", 1.0)
    return weather


def _weather_block(weather: dict[str, float] | None, source: str | None) -> dict[str, Any]:
    """Data-driven weather disclosure for ODI responses."""
    if weather:
        return {
            "available": True,
            "source": source or "supplied",
            "attribution": "Weather data by Open-Meteo.com (CC BY 4.0)",
        }
    return {"available": False, "source": "median"}


def _cache_key(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


class _BoundedCache:
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._store: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Any | None:
        with self._lock:
            value = self._store.get(key)
            if value is not None:
                self._store.move_to_end(key)
            return value

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            self._store[key] = value
            self._store.move_to_end(key)
            while len(self._store) > self.capacity:
                self._store.popitem(last=False)


class SerializedSnapshots:
    """Prior-match snapshots loaded from the bundle's npz state.

    Accepts a state directory containing snapshots.{npz,index.json}
    (bundle v3: state/pooled or state/ipl) or a whole v2 bundle dir.
    Both snapshot layouts are supported: v2 venue_team cartesian, and
    v3 venue/team split by competition context.
    """

    def __init__(
        self,
        bundle_dir: Path,
        player_attributes: dict[str, Any] | None = None,
        venue_physics: dict[str, Any] | None = None,
    ) -> None:
        # Milestone 14 reference tables from bundle metadata; absent
        # on old bundles -> unknown attributes/altitude.
        self._player_attributes = player_attributes or {}
        self._venue_physics = venue_physics or {}
        state_dir = bundle_dir
        if not (state_dir / "snapshots_index.json").is_file():
            state_dir = bundle_dir / "state"
        index = json.loads((state_dir / "snapshots_index.json").read_text())
        arrays = np.load(state_dir / "snapshots.npz")
        self._unknown = index["unknown_key"]
        self._batter = (
            index["batter_columns"],
            arrays["batter"],
            {k: i for i, k in enumerate(index["batter_keys"])},
        )
        self._bowler = (
            index["bowler_columns"],
            arrays["bowler"],
            {k: i for i, k in enumerate(index["bowler_keys"])},
        )
        self._matchup = (
            index["matchup_columns"],
            arrays["matchup"],
            {(b, w): i + 1 for i, (b, w) in enumerate(index["matchup_keys"])},
        )
        if "venue_team_keys" in index:
            self._venue_team = (
                index["venue_team_columns"],
                arrays["venue_team"],
                {tuple(k): i for i, k in enumerate(index["venue_team_keys"])},
            )
            self._venue = None
        else:
            self._venue_team = None
            self._venue = (
                index["venue_columns"],
                arrays["venue"],
                {tuple(k): i for i, k in enumerate(index["venue_keys"])},
            )
            self._team_batting = (
                index["team_batting_columns"],
                arrays["team_batting"],
                {tuple(k): i for i, k in enumerate(index["team_keys"])},
            )
            self._team_bowling = (
                index["team_bowling_columns"],
                arrays["team_bowling"],
                {tuple(k): i for i, k in enumerate(index["team_keys"])},
            )

    @staticmethod
    def _row(spec: Any, key: Any, default_row: int = 0) -> dict[str, Any]:
        columns, matrix, index = spec
        row = matrix[index.get(key, default_row)]
        return {column: float(row[j]) for j, column in enumerate(columns)}

    def bundle_for(
        self,
        batting_order,
        bowling_pool,
        venue_id,
        batting_team,
        bowling_team,
        competition_id: str = "ipl",
        batting_xi=None,
        bowling_xi=None,
    ):
        if self._venue_team is not None:
            venue_team = self._row(
                self._venue_team,
                (venue_id or self._unknown, batting_team, bowling_team),
            )
        else:
            venue_team = {
                **self._row(self._venue, (competition_id, venue_id or self._unknown)),
                **self._row(self._team_batting, (competition_id, batting_team)),
                **self._row(self._team_bowling, (competition_id, bowling_team)),
            }
        from cricket_predictor.features.reference import venue_physics_features

        batter_ids = list(dict.fromkeys([*batting_order, *(batting_xi or ())]))
        bowler_ids = list(dict.fromkeys([*bowling_pool, *(bowling_xi or ())]))
        # Venue physics table in bundle metadata is venue_id ->
        # {altitude_m, coordinate_precision}; convert to feature dict.
        physics_entry = self._venue_physics.get(venue_id or "")
        if physics_entry is not None and "venue_altitude_known" not in physics_entry:
            physics = venue_physics_features(venue_id, {venue_id: physics_entry})
        else:
            physics = physics_entry or venue_physics_features(venue_id, {})
        return SnapshotBundle(
            batter={p: self._row(self._batter, p) for p in batter_ids},
            bowler={p: self._row(self._bowler, p) for p in bowler_ids},
            matchup={
                (b, w): self._row(self._matchup, (b, w))
                for b in batting_order
                for w in bowling_pool
            },
            venue_team=venue_team,
            prior_batter=self._row(self._batter, self._unknown),
            prior_bowler=self._row(self._bowler, self._unknown),
            player_attributes={
                pid: self._player_attributes[pid]
                for pid in dict.fromkeys([*batter_ids, *bowler_ids])
                if pid in self._player_attributes
            },
            venue_physics=physics,
        )


def _load_event_table(bundle_dir: Path, name: str = "event_table.npz") -> EventTable:
    from cricket_predictor.simulator.engine import EVENT_FIELDS

    arrays = np.load(bundle_dir / "state" / name)
    events = {
        class_index: {field: arrays[f"{class_index}:{field}"] for field in EVENT_FIELDS}
        for class_index in range(len(OUTCOME_CLASSES))
    }
    return EventTable(events)


def _load_predictor(model_dir: Path, threads: int) -> NeuralEnsemblePredictor:
    """Neural ensemble from serialised encoder/vocabs + checkpoints.

    ``model_dir`` contains encoder.json/vocabs.json/metrics.json and
    full_seed*.pt (v2: <bundle>/model; v3: <bundle>/models/<route>).
    """
    from cricket_predictor.models.neural import NEURAL_CONFIG, _build_model, _require_torch
    from cricket_predictor.models.train import OneHotFeatureEncoder

    torch = _require_torch()
    torch.set_num_threads(threads)
    metrics = json.loads((model_dir / "metrics.json").read_text())
    encoder_data = json.loads((model_dir / "encoder.json").read_text())
    encoder = OneHotFeatureEncoder(encoder_data["columns"])
    encoder.numeric_columns = encoder_data["numeric_columns"]
    encoder.categorical_columns = encoder_data["categorical_columns"]
    encoder.medians_ = encoder_data["medians"]
    encoder.means_ = encoder_data["means"]
    encoder.stds_ = encoder_data["stds"]
    encoder.categories_ = encoder_data["categories"]
    encoder.feature_names_ = encoder_data["feature_names"]
    if len(encoder.feature_names_) != metrics["tabular_dim"]:
        raise ValueError("Bundle encoder width does not match the neural artifact")
    vocabs = json.loads((model_dir / "vocabs.json").read_text())
    vocab_sizes = {column: len(vocab) for column, vocab in vocabs.items()}
    if vocab_sizes != metrics["vocab_sizes"]:
        raise ValueError("Bundle vocabularies do not match the neural artifact")
    config = {**NEURAL_CONFIG, **metrics["config"]}
    config["hidden_dims"] = tuple(config["hidden_dims"])
    models, temperatures = [], []
    final_runs = metrics.get("final_runs") or metrics["variants"]["full"]["final_runs"]
    for run in final_runs:
        checkpoint = model_dir / f"full_seed{run['seed']}.pt"
        model = _build_model(
            metrics["tabular_dim"],
            vocab_sizes,
            "full",
            config,
            np.zeros(len(OUTCOME_CLASSES)),
        )
        model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        model.eval()
        models.append(model)
        temperatures.append(float(run["temperature"]))
    return NeuralEnsemblePredictor(models, temperatures, encoder, vocabs)


class PredictorService:
    """Bundle-backed next-ball prediction and innings simulation."""

    def __init__(
        self,
        bundle_dir: str | Path,
        *,
        threads: int | None = None,
        predictor: Any | None = None,
        snapshot_provider: Any | None = None,
        event_table: EventTable | None = None,
        metadata: dict[str, Any] | None = None,
        history_store: Any | None = None,
    ) -> None:
        """Load from ``bundle_dir``; injected parts are for tests."""
        load_started = time.perf_counter()
        self.bundle_dir = Path(bundle_dir)
        self.manifest = check_bundle(self.bundle_dir) if predictor is None else {}
        if threads is None:
            threads = int(os.environ.get("CRICKET_TORCH_THREADS", "2"))
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(var, str(threads))

        if metadata is None and predictor is None:
            metadata = json.loads((self.bundle_dir / "data" / "metadata.json").read_text())
        self._reference_attributes = (metadata or {}).get("player_attributes") or {}
        self._reference_venue_physics = (metadata or {}).get("venue_physics") or {}

        def _snapshots(path: Path) -> SerializedSnapshots:
            return SerializedSnapshots(
                path,
                player_attributes=self._reference_attributes,
                venue_physics=self._reference_venue_physics,
            )

        # Routes: "pooled" (T20, v3+), optionally "ipl" (dual design or
        # v2), and for v5 "odi_pooled" (+ "odi_only" if the ODI gate
        # failed). Each route carries its format for context building.
        self._routes: dict[str, dict[str, Any]] = {}
        if predictor is not None:
            self._routes["pooled"] = {"sim": predictor, "ball": predictor, "format": "T20"}
            if snapshot_provider is not None:
                self._routes["pooled"]["snapshots"] = snapshot_provider
        elif self.manifest.get("bundle_format_version", 2) in (3, 4, 5, 6, 7):
            pooled = _load_predictor(self.bundle_dir / "models" / "pooled", threads)
            self._routes["pooled"] = {
                "format": "T20",
                "sim": pooled,
                "ball": NeuralEnsemblePredictor(
                    pooled.models,
                    pooled.temperatures,
                    pooled.encoder,
                    pooled.vocabs,
                    chunk_size=pooled.chunk_size,
                ),
                "snapshots": _snapshots(self.bundle_dir / "state" / "pooled"),
            }
            if self.manifest.get("dual_bundle"):
                ipl = _load_predictor(self.bundle_dir / "models" / "ipl", threads)
                self._routes["ipl"] = {
                    "format": "T20",
                    "sim": ipl,
                    "ball": NeuralEnsemblePredictor(
                        ipl.models,
                        ipl.temperatures,
                        ipl.encoder,
                        ipl.vocabs,
                        chunk_size=ipl.chunk_size,
                    ),
                    "snapshots": _snapshots(self.bundle_dir / "state" / "ipl"),
                }
        else:
            legacy = _load_predictor(self.bundle_dir / "model", threads)
            self._routes["ipl"] = {
                "format": "T20",
                "sim": legacy,
                "ball": NeuralEnsemblePredictor(
                    legacy.models,
                    legacy.temperatures,
                    legacy.encoder,
                    legacy.vocabs,
                    chunk_size=legacy.chunk_size,
                ),
                "snapshots": _snapshots(self.bundle_dir),
            }
        if predictor is None and self.manifest.get("bundle_format_version", 2) in (5, 6, 7):
            for route_name in ("odi_pooled", "odi_only"):
                if route_name == "odi_only" and not self.manifest.get("odi_dual_bundle"):
                    continue
                odi_predictor = _load_predictor(self.bundle_dir / "models" / route_name, threads)
                self._routes[route_name] = {
                    "format": "ODI",
                    "sim": odi_predictor,
                    "ball": NeuralEnsemblePredictor(
                        odi_predictor.models,
                        odi_predictor.temperatures,
                        odi_predictor.encoder,
                        odi_predictor.vocabs,
                        chunk_size=odi_predictor.chunk_size,
                    ),
                    "snapshots": _snapshots(self.bundle_dir / "state" / route_name),
                }
        if predictor is None and self.manifest.get("bundle_format_version", 2) in (6, 7):
            for route_name in ("test_pooled", "test_only"):
                if route_name == "test_only" and not self.manifest.get("test_dual_bundle"):
                    continue
                test_predictor = _load_predictor(self.bundle_dir / "models" / route_name, threads)
                self._routes[route_name] = {
                    "format": "TEST",
                    "sim": test_predictor,
                    "ball": NeuralEnsemblePredictor(
                        test_predictor.models,
                        test_predictor.temperatures,
                        test_predictor.encoder,
                        test_predictor.vocabs,
                        chunk_size=test_predictor.chunk_size,
                    ),
                    "snapshots": _snapshots(self.bundle_dir / "state" / route_name),
                }
        default_route = "pooled" if "pooled" in self._routes else "ipl"
        self.sim_predictor = self._routes[default_route]["sim"]
        self.ball_predictor = self._routes[default_route]["ball"]
        if snapshot_provider is None:
            snapshot_provider = self._routes[default_route].get("snapshots")
        if event_table is None:
            event_table = _load_event_table(self.bundle_dir)
        self.event_tables: dict[str, EventTable] = {"T20": event_table}
        if predictor is None and self.manifest.get("bundle_format_version", 2) in (5, 6, 7):
            self.event_tables["ODI"] = _load_event_table(self.bundle_dir, "event_table_odi.npz")
        if predictor is None and self.manifest.get("bundle_format_version", 2) in (6, 7):
            self.event_tables["TEST"] = _load_event_table(self.bundle_dir, "event_table_test.npz")
        # Multi-day simulator calibration (time budget + follow-on
        # rates) ships in the v6 bundle; absent on older bundles.
        self.test_time_budgets: dict[int, Any] = {}
        self.test_follow_on_rates: dict[str, float] | None = None
        if predictor is None and self.manifest.get("bundle_format_version", 2) in (6, 7):
            from cricket_predictor.simulator.test_match import TimeBudget

            budget_path = self.bundle_dir / "state" / "test_time_budget.npz"
            if budget_path.is_file():
                arrays = np.load(budget_path)
                for days in (4, 5):
                    key = f"lost_balls_{days}day"
                    if key in arrays:
                        self.test_time_budgets[days] = TimeBudget(
                            lost_balls_samples={days: arrays[key].astype(np.int64)},
                            scheduled_days=days,
                        )
            rates_path = self.bundle_dir / "state" / "test_follow_on.json"
            if rates_path.is_file():
                self.test_follow_on_rates = json.loads(rates_path.read_text()).get("rates")
            missing = [
                name
                for name, value in (
                    ("test_time_budget", self.test_time_budgets),
                    ("test_follow_on", self.test_follow_on_rates),
                )
                if not value
            ]
            if missing:
                log_event(
                    logger,
                    logging.WARNING,
                    "bundle.component_missing",
                    "bundle lacks Test calibration; Test simulations use defaults",
                    missing=missing,
                )
        if metadata is None:
            metadata = json.loads((self.bundle_dir / "data" / "metadata.json").read_text())
        self.snapshot_provider = snapshot_provider
        self.event_table = event_table
        self.metadata = metadata
        self._legacy_metadata = "competitions" not in self.metadata
        if self._legacy_metadata:
            self.metadata["competitions"] = [
                {
                    "competition_id": "ipl",
                    "name": "Indian Premier League",
                    "teams": self.metadata.get("teams", []),
                    "venues": self.metadata.get("venues", []),
                }
            ]
        self.model_version = self.metadata.get("model_version", MODEL_VERSION)
        # What-if history ships in bundle format v4 (T20) / v5 (+ODI);
        # older bundles keep serving everything else with what-if
        # unavailable for the missing format.
        self.history_stores: dict[str, Any] = {}
        if history_store is not None:
            self.history_stores[history_store.match_format] = history_store
        elif predictor is None:
            from cricket_predictor.whatif import HistoryStore

            t20_store = HistoryStore.load(self.bundle_dir)
            if t20_store is not None:
                self.history_stores["T20"] = t20_store
            odi_store = HistoryStore.load(self.bundle_dir, prefix="history_odi")
            if odi_store is not None:
                self.history_stores["ODI"] = odi_store
        self.history_store = self.history_stores.get("T20")
        self.metadata["whatif_available"] = bool(self.history_stores)
        self.metadata["whatif_formats"] = sorted(self.history_stores)
        self.metadata.setdefault(
            "formats", sorted({r.get("format", "T20") for r in self._routes.values()})
        )
        # Milestone 14 ODI weather: live forecast provider over the
        # bundle's venue reference. Inert on bundles without weather
        # enabled / without data/venues_odi.json (median path).
        self.odi_weather_enabled = bool(self.manifest.get("odi_weather_enabled"))
        self.metadata["odi_weather_enabled"] = self.odi_weather_enabled
        self._odi_weather_provider = None
        venues_path = self.bundle_dir / "data" / "venues_odi.json"
        if predictor is None and self.odi_weather_enabled and venues_path.is_file():
            from cricket_predictor.enrichment.weather import OdiWeatherProvider

            self._odi_weather_provider = OdiWeatherProvider(json.loads(venues_path.read_text()))
        self._whatif_cache = _BoundedCache(32)

        self._ball_lock = threading.Lock()
        self._sim_lock = threading.Lock()
        self._ball_cache = _BoundedCache(512)
        self._sim_cache = _BoundedCache(32)
        self._dp_cache = _BoundedCache(64)
        # Exact DP chase win probability (Milestone 9): endgame window
        # only, because the aggregated state count grows exponentially
        # in balls remaining. Env-tunable; disable with
        # CRICKET_EXACT_DP=0.
        self._dp_enabled = os.environ.get("CRICKET_EXACT_DP", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )
        self._dp_max_balls_left = int(os.environ.get("CRICKET_DP_MAX_BALLS_LEFT", "12"))
        self._dp_epsilon = float(os.environ.get("CRICKET_DP_EPSILON", "1e-7"))
        self._dp_max_states = int(os.environ.get("CRICKET_DP_MAX_STATES", "30000"))
        self._dp_max_discarded = float(os.environ.get("CRICKET_DP_MAX_DISCARDED", "0.01"))
        if self._dp_enabled:
            warm_branch_cache(self.event_table)
        log_event(
            logger,
            logging.INFO,
            "bundle.loaded",
            "serving bundle loaded",
            model_version=self.model_version,
            bundle_format_version=self.manifest.get("bundle_format_version"),
            routes=sorted(self._routes),
            whatif_formats=self.metadata["whatif_formats"],
            duration_ms=round((time.perf_counter() - load_started) * 1000, 1),
        )

    @contextmanager
    def _sim_slot(self, operation: str, competition: str, n_sims: int) -> Iterator[None]:
        """Hold the single simulation slot; log the queue and run times."""
        queued = time.perf_counter()
        with self._sim_lock:
            started = time.perf_counter()
            yield
            finished = time.perf_counter()
        log_event(
            logger,
            logging.INFO,
            "sim.completed",
            "simulation finished",
            operation=operation,
            competition=competition,
            n_sims=n_sims,
            queue_ms=round((started - queued) * 1000, 1),
            duration_ms=round((finished - started) * 1000, 1),
        )

    @property
    def supported_competitions(self) -> set[str]:
        return {c["competition_id"] for c in self.metadata.get("competitions", [])}

    def competition_format(self, competition: str) -> str:
        for entry in self.metadata.get("competitions", []):
            if entry["competition_id"] == competition:
                return entry.get("format", "T20")
        from cricket_predictor.competitions import format_of

        return format_of(competition)

    def odi_live_weather(self, venue_id: str | None) -> dict[str, float] | None:
        """Live ODI morning weather for a venue, or None (median path).

        Fetches (cached) outside the ball/sim locks; callers attach the
        result as ``_weather`` so next-ball, simulation, DP and the
        particle filter all see identical conditions, and cache keys
        (which hash the full request) cannot cross weather states.
        """
        if self._odi_weather_provider is None:
            return None
        return self._odi_weather_provider.get(venue_id)

    def _route(self, competition: str) -> dict[str, Any]:
        if competition not in self.supported_competitions:
            raise ValueError(
                f"Competition {competition!r} is not supported by the served bundle "
                f"(supported: {sorted(self.supported_competitions)})"
            )
        if self.competition_format(competition) == "TEST":
            if competition == "test" and "test_only" in self._routes:
                return self._routes["test_only"]
            if "test_pooled" in self._routes:
                return self._routes["test_pooled"]
            raise ValueError(
                f"Competition {competition!r} needs the Test model, which is "
                "not in the served bundle (needs bundle format v6)."
            )
        if self.competition_format(competition) == "ODI":
            if competition == "odi" and "odi_only" in self._routes:
                return self._routes["odi_only"]
            if "odi_pooled" in self._routes:
                return self._routes["odi_pooled"]
            raise ValueError(
                f"Competition {competition!r} needs the ODI model, which is "
                "not in the served bundle (needs bundle format v5)."
            )
        if competition == "ipl" and "ipl" in self._routes:
            return self._routes["ipl"]
        if "pooled" in self._routes:
            return self._routes["pooled"]
        return self._routes["ipl"]

    def _event_table_for(self, competition: str) -> EventTable:
        return self.event_tables.get(self.competition_format(competition), self.event_table)

    def _squad_ids(self, team: str, competition: str = "ipl") -> list[str]:
        for entry in self.metadata.get("competitions", []):
            if entry["competition_id"] == competition:
                for team_entry in entry.get("teams", []):
                    if team_entry["name"] == team:
                        return [p["player_id"] for p in team_entry["squad"]]
        if self._legacy_metadata:
            for entry in self.metadata.get("teams", []):
                if entry["name"] == team:
                    return [p["player_id"] for p in entry["squad"]]
        return []

    def _player_name(self, player_id: str) -> str:
        return self._names().get(player_id, player_id)

    def _names(self) -> dict[str, str]:
        cached = getattr(self, "_name_map", None)
        if cached is None:
            cached = {p["player_id"]: p["name"] for p in self.metadata["players"]}
            self._name_map = cached
        return cached

    # -- context construction ------------------------------------------

    def _context(
        self,
        *,
        competition: str = "ipl",
        batting_team: str,
        bowling_team: str,
        batting_order: list[str],
        bowling_pool: list[str],
        venue_id: str | None,
        innings_number: int,
        target_runs: int | None,
        season_start_year: int = 2025,
        bowling_plan: tuple[str | None, ...] | None = None,
        innings_overs: float | None = None,
        innings_totals: tuple[dict[str, Any], ...] = (),
        match_legal_balls_before_innings: int = 0,
        batting_xi: list[str] | None = None,
        bowling_xi: list[str] | None = None,
        batting_xi_known: bool = True,
        bowling_xi_known: bool = True,
        appeared_batter_ids: tuple[str, ...] | None = None,
        bowler_legal_balls_xi: tuple[tuple[str, int], ...] = (),
        match_date: str | None = None,
        weather: dict[str, float] | None = None,
    ) -> InningsContext:
        route = self._route(competition)
        provider = route.get("snapshots") or self.snapshot_provider
        bundle = provider.bundle_for(
            batting_order,
            bowling_pool,
            venue_id,
            batting_team,
            bowling_team,
            competition_id=competition,
            batting_xi=batting_xi,
            bowling_xi=bowling_xi,
        )
        from cricket_predictor.competitions import (
            FORMAT_MAX_BOWLER_OVERS,
            FORMAT_OVERS,
            rules_version_for,
        )

        match_format = route.get("format", "T20")
        scheduled_overs = FORMAT_OVERS[match_format]
        if match_format == "TEST":
            from cricket_predictor.competitions import (
                LEGAL_BALLS_PER_DAY,
                scheduled_days_of,
            )

            scheduled_days = scheduled_days_of(competition) or 5
            total_legal_balls = scheduled_days * LEGAL_BALLS_PER_DAY
        else:
            scheduled_days = 0
            total_overs = innings_overs if innings_overs else scheduled_overs
            total_legal_balls = int(round(total_overs * 6))
        return InningsContext(
            batting_team=batting_team,
            bowling_team=bowling_team,
            competition=competition,
            rules_version=rules_version_for(competition, season_start_year),
            batting_order=tuple(batting_order),
            bowling_pool=tuple(bowling_pool),
            venue_id=venue_id,
            season_start_year=season_start_year,
            innings_number=innings_number,
            target_runs=target_runs,
            total_legal_balls=total_legal_balls,
            max_bowler_overs=FORMAT_MAX_BOWLER_OVERS[match_format],
            match_format=match_format,
            overs_per_innings=scheduled_overs,
            bowling_plan=bowling_plan,
            scheduled_days=scheduled_days,
            innings_totals=tuple(innings_totals),
            match_legal_balls_before_innings=match_legal_balls_before_innings,
            batting_xi=tuple(batting_xi[:11]) if batting_xi else None,
            bowling_xi=tuple(bowling_xi[:11]) if bowling_xi else None,
            batting_xi_known=batting_xi_known,
            bowling_xi_known=bowling_xi_known,
            appeared_batter_ids=appeared_batter_ids,
            bowler_legal_balls_xi=bowler_legal_balls_xi,
            # Age features are as of the snapshot date unless the
            # caller supplies the actual match date (live/what-if).
            match_date=match_date or SNAPSHOT_AS_OF.isoformat(),
            snapshot=bundle,
            # ODI route only: weather columns exist only in that encoder.
            weather=weather if match_format == "ODI" else None,
        )

    def _order_with(
        self, team: str, first: list[str], size: int = 11, competition: str = "ipl"
    ) -> list[str]:
        order = list(dict.fromkeys(first))
        for player_id in self._squad_ids(team, competition):
            if player_id not in order:
                order.append(player_id)
        filler = 0
        while len(order) < size:
            order.append(f"unknown-batter-{filler}")
            filler += 1
        return order[:size]

    def _pool_with(
        self, team: str, first: list[str], size: int = 6, competition: str = "ipl"
    ) -> list[str]:
        pool = list(dict.fromkeys(first))
        for player_id in self._squad_ids(team, competition):
            if player_id not in pool:
                pool.append(player_id)
        filler = 0
        while len(pool) < 5:  # allocation rules need at least five bowlers
            pool.append(f"unknown-bowler-{filler}")
            filler += 1
        return pool[: max(size, len(first))]

    # -- next ball -------------------------------------------------------

    def next_ball(self, request: dict[str, Any]) -> dict[str, Any]:
        key = _cache_key(request)
        cached = self._ball_cache.get(key)
        if cached is not None:
            return cached
        competition = request.get("competition") or "ipl"
        route = self._route(competition)
        supplied_order = list(request.get("batting_order") or [])
        if supplied_order:
            batting_order = self._order_with(
                request["batting_team"], supplied_order, competition=competition
            )
            batting_xi = batting_order
            batting_xi_known = len(supplied_order) >= 11
        else:
            batting_order = self._order_with(
                request["batting_team"],
                [request["striker_id"], request["non_striker_id"]],
                competition=competition,
            )
            # Estimated XI: bundle squad (last-seen XI), flag 0, exactly
            # the builder's masked-training fallback.
            batting_xi = self._squad_ids(request["batting_team"], competition)[:11] or batting_order
            batting_xi_known = False
        bowling_pool = self._pool_with(
            request["bowling_team"], [request["bowler_id"]], competition=competition
        )
        supplied_bowling_xi = list(request.get("bowling_xi") or [])
        if supplied_bowling_xi:
            bowling_xi = supplied_bowling_xi[:11]
            bowling_xi_known = len(supplied_bowling_xi) >= 11
        else:
            bowling_xi = self._squad_ids(request["bowling_team"], competition)[:11] or bowling_pool
            bowling_xi_known = False
        dismissed = list(request.get("dismissed_batter_ids") or [])
        appeared = tuple(
            dict.fromkeys([request["striker_id"], request["non_striker_id"], *dismissed])
        )
        striker_pos = (
            batting_order.index(request["striker_id"])
            if request["striker_id"] in batting_order
            else 0
        )
        non_striker_pos = (
            batting_order.index(request["non_striker_id"])
            if request["non_striker_id"] in batting_order
            else 1
        )
        legal_balls = request["over"] * 6 + request["ball_in_over"]
        from cricket_predictor.competitions import FORMAT_OVERS

        scheduled = FORMAT_OVERS[route.get("format", "T20")]
        plan = None
        if legal_balls % 6 == 0 and scheduled:
            plan = tuple(
                request["bowler_id"] if over == request["over"] else None
                for over in range(scheduled)
            )
        innings_totals = tuple(request.get("innings_totals") or ())
        context = self._context(
            competition=competition,
            batting_team=request["batting_team"],
            bowling_team=request["bowling_team"],
            batting_order=batting_order,
            bowling_pool=bowling_pool,
            venue_id=request.get("venue_id"),
            innings_number=request["innings_number"],
            target_runs=request.get("target_runs"),
            bowling_plan=plan,
            innings_overs=request.get("innings_overs"),
            innings_totals=innings_totals,
            match_legal_balls_before_innings=int(
                request.get("match_legal_balls_before_innings")
                or sum(int(t.get("legal_balls", 0)) for t in innings_totals)
            ),
            batting_xi=batting_xi,
            bowling_xi=bowling_xi,
            batting_xi_known=batting_xi_known,
            bowling_xi_known=bowling_xi_known,
            appeared_batter_ids=appeared,
            bowler_legal_balls_xi=tuple(
                (entry["player_id"], int(entry.get("legal_balls", 0)))
                for entry in request.get("bowler_figures", [])
            ),
            match_date=request.get("match_date"),
            weather=_sanitised_weather(request.get("_weather") or request.get("weather")),
        )
        initial = InitialState(
            score=request["score"],
            wickets=request["wickets"],
            legal_balls=legal_balls,
            striker_pos=striker_pos,
            non_striker_pos=non_striker_pos,
            next_batter_pos=min(
                max(striker_pos, non_striker_pos) + 1 if supplied_order else 2 + request["wickets"],
                10,
            ),
            batter_figures={
                striker_pos: {
                    "balls": request.get("striker_balls", 0),
                    "runs": request.get("striker_runs", 0),
                },
                non_striker_pos: {
                    "balls": request.get("non_striker_balls", 0),
                    "runs": request.get("non_striker_runs", 0),
                },
            },
            partnership_runs=request.get("partnership_runs", 0),
            partnership_balls=request.get("partnership_balls", 0),
            current_bowler_id=request["bowler_id"] if legal_balls % 6 else None,
            bowler_figures={
                request["bowler_id"]: {
                    "legal": request.get("bowler_legal_balls", 0),
                    "attempts": request.get("bowler_legal_balls", 0),
                    "conceded": request.get("bowler_runs_conceded", 0),
                    "wickets": request.get("bowler_wickets", 0),
                }
            },
        )
        if route.get("format") == "TEST":
            state = self._test_single_state(request, context, batting_order, bowling_pool)
        else:
            state = SimulationState([context], [1], [initial])
        ball_predictor = route["ball"]
        with self._ball_lock:
            prepare = getattr(ball_predictor, "prepare", None)
            if callable(prepare):
                # Test states carry one context per team x innings; the
                # predictor indexes entity codes by state.context_idx.
                prepare(state.contexts if route.get("format") == "TEST" else [context])
            if route.get("format") != "TEST":
                state.ensure_bowler(np.array([0]))
            probabilities = np.asarray(
                ball_predictor.predict(state, np.array([0])), dtype=np.float64
            )[0]
        if not np.isfinite(probabilities).all() or probabilities.sum() <= 0:
            log_event(
                logger,
                logging.ERROR,
                "model.invalid_output",
                "model returned unusable probabilities",
                operation="next_ball",
                competition=competition,
            )
        probabilities = probabilities / probabilities.sum()
        static_probabilities = probabilities
        latent_factors = request.get("_latent_factors")
        if latent_factors:
            factors = np.asarray(latent_factors, dtype=np.float64)
            weights = np.asarray(
                request.get("_latent_weights") or [1.0 / len(factors)] * len(factors),
                dtype=np.float64,
            )
            weights = weights / weights.sum()
            adjusted = adjust_probabilities(
                np.broadcast_to(probabilities, (len(factors), len(OUTCOME_CLASSES))),
                factors,
                route.get("format", "T20"),
            )
            probabilities = weights @ adjusted
            probabilities = probabilities / probabilities.sum()
        distribution = [
            {"outcome": outcome, "probability": float(probabilities[i])}
            for i, outcome in enumerate(OUTCOME_CLASSES)
        ]
        expected_runs = float(
            sum(p * _OUTCOME_RUNS[o] for p, o in zip(probabilities, OUTCOME_CLASSES, strict=True))
        )
        warnings = []
        known = self._names()
        for label, player_id in (
            ("striker", request["striker_id"]),
            ("bowler", request["bowler_id"]),
        ):
            if player_id not in known:
                warnings.append(
                    f"Unknown {label} id; treated as a debutant with league-average priors."
                )
        result = {
            "model_version": self.model_version,
            "distribution": distribution,
            "expected_runs": expected_runs,
            "wicket_probability": float(probabilities[OUTCOME_CLASSES.index("wicket")]),
            "boundary_probability": float(
                probabilities[OUTCOME_CLASSES.index("4")]
                + probabilities[OUTCOME_CLASSES.index("6")]
            ),
            "warnings": warnings,
            "state": {k: v for k, v in request.items() if not k.startswith("_")},
        }
        if route.get("format") == "ODI":
            result["weather"] = _weather_block(
                _sanitised_weather(request.get("_weather") or request.get("weather")),
                request.get("_weather_source"),
            )
        if latent_factors:
            result["conditions"] = request.get("_latent_summary")
            result["static_distribution"] = [
                {"outcome": outcome, "probability": float(static_probabilities[i])}
                for i, outcome in enumerate(OUTCOME_CLASSES)
            ]
        self._ball_cache.put(key, result)
        return result

    # -- what-if counterfactual simulator (Milestone 11) -----------------

    @property
    def whatif_available(self) -> bool:
        return bool(self.history_stores)

    def _require_history(self, match_format: str = "T20") -> Any:
        store = self.history_stores.get(match_format)
        if store is None:
            raise LookupError(
                f"What-if history for {match_format} is not in this serving "
                "bundle (needs bundle format v4 for T20, v5 for ODI); the "
                "rest of the app is unaffected."
            )
        return store

    def _history_for_match(self, match_id: str) -> Any:
        for store in self.history_stores.values():
            if match_id in store.by_id:
                return store
        # Default error path names the T20 store requirement.
        return self._require_history("T20")

    def whatif_search(self, **filters: Any) -> dict[str, Any]:
        match_format = filters.pop("format", None) or "T20"
        return self._require_history(match_format).search(**filters)

    def whatif_detail(self, match_id: str) -> dict[str, Any]:
        return self._history_for_match(match_id).detail(match_id)

    def whatif_parse(self, request: dict[str, Any]) -> dict[str, Any]:
        from cricket_predictor.whatif import parse_whatif_text

        return parse_whatif_text(
            self._history_for_match(request["match_id"]),
            match_id=request["match_id"],
            innings_number=int(request.get("innings", 1)),
            branch_index=int(request.get("branch_index", 0)),
            text=str(request.get("text", "")),
        )

    def whatif_simulate(self, request: dict[str, Any]) -> dict[str, Any]:
        from cricket_predictor.whatif import run_whatif

        store = self._history_for_match(request["match_id"])
        key = _cache_key({"whatif": request})
        cached = self._whatif_cache.get(key)
        if cached is not None:
            return cached
        order = store.by_id.get(request["match_id"])
        if order is None:
            raise ValueError(f"Unknown match_id {request['match_id']!r}")
        competition = store.matches[order]["competition"]
        route = self._route(competition)
        n_sims = int(request.get("n_sims", DEFAULT_SIMS))
        with self._sim_slot("whatif", competition, n_sims):
            cached = self._whatif_cache.get(key)
            if cached is not None:
                return cached
            result = run_whatif(
                store,
                route["sim"],
                self._event_table_for(competition),
                match_id=request["match_id"],
                innings_number=int(request.get("innings", 1)),
                branch_index=int(request.get("branch_index", 0)),
                edit=dict(request.get("edit") or {}),
                n_sims=n_sims,
                seed=int(request.get("seed", 20261228)),
                dp_max_balls_left=self._dp_max_balls_left,
                exact_dp_enabled=self._dp_enabled,
            )
            self._whatif_cache.put(key, result)
            return result

    # -- simulation ------------------------------------------------------

    def simulate_innings(self, request: dict[str, Any]) -> dict[str, Any]:
        key = _cache_key(request)
        cached = self._sim_cache.get(key)
        if cached is not None:
            return cached
        n_sims = int(request.get("n_sims", DEFAULT_SIMS))
        seed = int(request.get("seed", 42))
        competition = request.get("competition") or "ipl"
        route = self._route(competition)
        if route.get("format") == "TEST":
            result = self._simulate_test_match(request, route, n_sims=n_sims, seed=seed)
            self._sim_cache.put(key, result)
            return result
        batting_order = self._order_with(
            request["batting_team"],
            list(request["batting_order"]),
            competition=competition,
        )
        # Respect the caller's pool exactly: it is the attack being modelled.
        bowling_pool = list(dict.fromkeys(request["bowling_pool"]))
        legal_balls = request["over"] * 6 + request["ball_in_over"]
        from cricket_predictor.competitions import FORMAT_OVERS

        scheduled = FORMAT_OVERS[route.get("format", "T20")]
        plan = None
        if legal_balls % 6 == 0 and request.get("current_bowler_id"):
            plan = tuple(
                request["current_bowler_id"] if over == request["over"] else None
                for over in range(scheduled)
            )
        supplied_bowling_xi = list(request.get("bowling_xi") or [])
        context = self._context(
            competition=competition,
            batting_team=request["batting_team"],
            bowling_team=request["bowling_team"],
            batting_order=batting_order,
            bowling_pool=bowling_pool,
            venue_id=request.get("venue_id"),
            innings_number=request["innings_number"],
            target_runs=request.get("target_runs"),
            bowling_plan=plan,
            innings_overs=request.get("innings_overs"),
            batting_xi=batting_order,
            # Caller order is the XI when supplied in full; padded
            # orders are estimates. Bowling XI defaults to the bundle
            # squad estimate unless supplied (pool is only the attack).
            batting_xi_known=len(request["batting_order"]) >= 11,
            bowling_xi=supplied_bowling_xi[:11]
            or self._squad_ids(request["bowling_team"], competition)[:11]
            or bowling_pool,
            bowling_xi_known=len(supplied_bowling_xi) >= 11,
            bowler_legal_balls_xi=tuple(
                (entry["player_id"], int(entry.get("legal_balls", 0)))
                for entry in request.get("bowler_figures", [])
            ),
            match_date=request.get("match_date"),
            weather=_sanitised_weather(request.get("_weather") or request.get("weather")),
        )
        striker_id = request.get("striker_id") or batting_order[0]
        non_striker_id = request.get("non_striker_id") or batting_order[1]
        striker_pos = batting_order.index(striker_id)
        non_striker_pos = batting_order.index(non_striker_id)
        figures: dict[int, dict[str, int]] = {}
        for entry in request.get("batter_figures", []):
            if entry["player_id"] in batting_order:
                figures[batting_order.index(entry["player_id"])] = {
                    "balls": entry.get("balls", 0),
                    "runs": entry.get("runs", 0),
                }
        bowler_figures = {
            entry["player_id"]: {
                "legal": entry.get("legal_balls", 0),
                "attempts": entry.get("legal_balls", 0),
                "conceded": entry.get("runs_conceded", 0),
                "wickets": entry.get("wickets", 0),
            }
            for entry in request.get("bowler_figures", [])
            if entry["player_id"] in bowling_pool
        }
        current_bowler = request.get("current_bowler_id")
        initial = InitialState(
            score=request["score"],
            wickets=request["wickets"],
            legal_balls=legal_balls,
            striker_pos=striker_pos,
            non_striker_pos=non_striker_pos,
            next_batter_pos=min(max(striker_pos, non_striker_pos) + 1, len(batting_order) - 1),
            batter_figures=figures,
            bowler_figures=bowler_figures,
            current_bowler_id=current_bowler if legal_balls % 6 else None,
            previous_bowler_id=request.get("previous_bowler_id"),
        )
        latent_factors = request.get("_latent_factors")
        sim_predictor = route["sim"]
        if latent_factors:
            factors = np.asarray(latent_factors, dtype=np.float64)
            if len(factors) != n_sims:
                rng = np.random.default_rng(seed)
                factors = factors[rng.integers(0, len(factors), size=n_sims)]
            sim_predictor = FactorPredictor(route["sim"], factors, route.get("format", "T20"))
        with self._sim_slot("innings", competition, n_sims):
            event_table = self._event_table_for(competition)
            result = simulate(
                [context],
                sim_predictor,
                event_table,
                n_sims=n_sims,
                seed=seed,
                initial_states=[initial],
            )
            over_result = simulate(
                [context],
                sim_predictor,
                event_table,
                n_sims=n_sims,
                seed=seed,
                initial_states=[initial],
                stop_after_over=True,
            )
            dp_result = None
            balls_left = context.total_legal_balls - legal_balls
            if (
                self._dp_enabled
                and context.target_runs is not None
                and 0 < balls_left <= self._dp_max_balls_left
            ):
                dp_key = _cache_key(
                    {k: v for k, v in request.items() if k not in ("n_sims", "seed")}
                )
                dp_result = self._dp_cache.get(dp_key)
                if dp_result is None:
                    dp_predictor = route["sim"]
                    if latent_factors:
                        # Exact DP at the posterior-mean factor; it does
                        # not integrate over the full posterior.
                        mean_factor = np.asarray(latent_factors, dtype=np.float64).mean(axis=0)
                        dp_predictor = FactorPredictor(
                            route["sim"], mean_factor, route.get("format", "T20")
                        )
                    try:
                        candidate = chase_win_probability_exact(
                            context,
                            dp_predictor,
                            event_table,
                            initial,
                            epsilon=self._dp_epsilon,
                            max_states=self._dp_max_states,
                        )
                    except Exception as exc:  # DP must never break simulation
                        candidate = None
                        log_event(
                            logger,
                            logging.WARNING,
                            "sim.exact_dp_failed",
                            "exact chase probability failed; using the simulated one",
                            exc_info=exc,
                            competition=competition,
                            balls_left=balls_left,
                        )
                    if candidate is not None and candidate.discarded_mass <= self._dp_max_discarded:
                        dp_result = candidate
                        self._dp_cache.put(dp_key, dp_result)
        rows = result.rows_for_context(0)
        over_rows = over_result.rows_for_context(0)
        over_runs = over_result.final_score[over_rows] - over_result.initial_score[over_rows]
        over_wickets = over_result.final_wickets[over_rows] - over_result.initial_wickets[over_rows]
        summary = innings_summary(result, 0)
        if context.target_runs is not None:
            if dp_result is not None:
                summary["chase_mc"] = summary["chase"]
                summary["chase"] = {
                    "win": dp_result.win,
                    "tie": dp_result.tie,
                    "loss": dp_result.loss,
                }
                summary["chase_method"] = "exact-dp"
                summary["chase_discarded_mass"] = dp_result.discarded_mass
                summary["chase_dp_states"] = dp_result.total_states
                if latent_factors:
                    summary["chase_conditions"] = "posterior-mean"
            else:
                summary["chase_method"] = "monte-carlo"
        response = {
            "model_version": self.model_version,
            "n_sims": n_sims,
            "seed": seed,
            "innings": summary,
            "final_score_histogram": _histogram(result.final_score[rows], bin_width=10),
            "next_over": {
                "runs": summarise_distribution(over_runs),
                "wickets": summarise_distribution(over_wickets),
                "runs_histogram": _histogram(over_runs, bin_width=2),
                "prob_wicket": float(np.mean(over_wickets >= 1)),
            },
            "batters": [
                {
                    **batter_summary(result, 0, position),
                    "name": self._player_name(batting_order[position - 1]),
                }
                for position in range(1, len(batting_order) + 1)
            ],
            "bowlers": [
                {**bowler_summary(result, 0, bowler_id), "name": self._player_name(bowler_id)}
                for bowler_id in bowling_pool
            ],
            "state": {k: v for k, v in request.items() if not k.startswith("_")},
        }
        if route.get("format") == "ODI":
            response["weather"] = _weather_block(
                _sanitised_weather(request.get("_weather") or request.get("weather")),
                request.get("_weather_source"),
            )
        if latent_factors:
            response["conditions"] = request.get("_latent_summary")
        self._sim_cache.put(key, response)
        return response

    # -- multi-day (Test/first-class) serving, Milestone 13 ---------------

    def _test_setup_and_entry(
        self, request: dict[str, Any], route: dict[str, Any]
    ) -> tuple[Any, Any]:
        """Build TestMatchSetup/TestEntryState from an API/live request.

        Request carries the current innings (batting/bowling teams,
        order/pool, score state) plus completed ``innings_totals``
        (team names). The other team's order/pool come from
        ``other_batting_order``/``other_bowling_pool`` when supplied,
        else the bundle squad for that team.
        """
        from cricket_predictor.competitions import scheduled_days_of
        from cricket_predictor.simulator.test_match import TestEntryState, TestMatchSetup

        competition = request.get("competition") or "test"
        batting_team = request["batting_team"]
        bowling_team = request["bowling_team"]
        batting_order = self._order_with(
            batting_team, list(request.get("batting_order") or []), competition=competition
        )
        bowling_pool = self._pool_with(
            bowling_team,
            list(dict.fromkeys(request.get("bowling_pool") or [])),
            competition=competition,
        )
        other_order = self._order_with(
            bowling_team,
            list(request.get("other_batting_order") or []),
            competition=competition,
        )
        other_pool = self._pool_with(
            batting_team,
            list(dict.fromkeys(request.get("other_bowling_pool") or [])),
            competition=competition,
        )
        # Team 0 is the side that batted first when known, else the
        # current batting side; probabilities are reported by team name.
        totals_in = list(request.get("innings_totals") or [])
        if totals_in:
            first_team = totals_in[0].get("team")
            team_names = (
                (first_team, bowling_team if first_team == batting_team else batting_team)
                if first_team in (batting_team, bowling_team)
                else (batting_team, bowling_team)
            )
        else:
            team_names = (batting_team, bowling_team)
        orders_by_team = {batting_team: tuple(batting_order), bowling_team: tuple(other_order)}
        pools_by_team = {bowling_team: tuple(bowling_pool), batting_team: tuple(other_pool)}
        # XI knowledge: supplied full order/XI = known; squad padding
        # (other team not supplied) = estimate, flag 0.
        xi_by_team = {
            batting_team: tuple(
                (list(request.get("other_bowling_xi") or []) or batting_order)[:11]
            ),
            bowling_team: tuple((list(request.get("bowling_xi") or []) or other_order)[:11]),
        }
        known_by_team = {
            batting_team: len(request.get("batting_order") or []) >= 11
            or len(request.get("other_bowling_xi") or []) >= 11,
            bowling_team: len(request.get("other_batting_order") or []) >= 11
            or len(request.get("bowling_xi") or []) >= 11,
        }
        provider = route.get("snapshots") or self.snapshot_provider
        snapshots = []
        for team in team_names:
            other = team_names[1] if team == team_names[0] else team_names[0]
            snapshots.append(
                provider.bundle_for(
                    list(orders_by_team[team]),
                    list(pools_by_team[other]),
                    request.get("venue_id"),
                    team,
                    other,
                    competition_id=competition,
                    batting_xi=list(xi_by_team[team]),
                    bowling_xi=list(xi_by_team[other]),
                )
            )
        from cricket_predictor.competitions import rules_version_for

        setup = TestMatchSetup(
            competition=competition,
            team_names=(team_names[0], team_names[1]),
            batting_orders=(orders_by_team[team_names[0]], orders_by_team[team_names[1]]),
            bowling_pools=(pools_by_team[team_names[0]], pools_by_team[team_names[1]]),
            venue_id=request.get("venue_id"),
            rules_version=rules_version_for(competition, 2025),
            toss_decision=request.get("toss_decision"),
            scheduled_days=scheduled_days_of(competition) or 5,
            snapshots=(snapshots[0], snapshots[1]),
            batting_xis=(xi_by_team[team_names[0]], xi_by_team[team_names[1]]),
            bowling_xis=(xi_by_team[team_names[0]], xi_by_team[team_names[1]]),
            xi_known=(known_by_team[team_names[0]], known_by_team[team_names[1]]),
            match_date=request.get("match_date") or SNAPSHOT_AS_OF.isoformat(),
        )
        innings_number = int(request.get("innings_number", 1))
        if len(totals_in) != innings_number - 1:
            raise ValueError(
                "innings_totals must list every completed innings "
                f"({innings_number - 1} expected for innings {innings_number})"
            )
        if any(total.get("team") not in team_names for total in totals_in):
            raise ValueError("innings_totals teams must be the two match teams")
        totals = tuple(
            {
                "team": team_names.index(total["team"]),
                "runs": int(total.get("runs", 0)),
                "wickets": int(total.get("wickets", 0)),
                "legal_balls": int(total.get("legal_balls", 0)),
            }
            for total in totals_in
        )
        legal_balls = int(request.get("over", 0)) * 6 + int(request.get("ball_in_over", 0))
        if request.get("legal_balls") is not None:
            legal_balls = int(request["legal_balls"])
        striker_id = request.get("striker_id") or batting_order[0]
        non_striker_id = request.get("non_striker_id") or batting_order[1]
        striker_pos = batting_order.index(striker_id) if striker_id in batting_order else 0
        non_striker_pos = (
            batting_order.index(non_striker_id) if non_striker_id in batting_order else 1
        )
        figures: dict[int, dict[str, int]] = {}
        for entry_fig in request.get("batter_figures", []):
            if entry_fig["player_id"] in batting_order:
                figures[batting_order.index(entry_fig["player_id"])] = {
                    "balls": entry_fig.get("balls", 0),
                    "runs": entry_fig.get("runs", 0),
                }
        if request.get("striker_runs") is not None:
            figures[striker_pos] = {
                "balls": request.get("striker_balls", 0),
                "runs": request.get("striker_runs", 0),
            }
            figures[non_striker_pos] = {
                "balls": request.get("non_striker_balls", 0),
                "runs": request.get("non_striker_runs", 0),
            }
        bowler_figures = {
            entry_fig["player_id"]: {
                "legal": entry_fig.get("legal_balls", 0),
                "attempts": entry_fig.get("legal_balls", 0),
                "conceded": entry_fig.get("runs_conceded", 0),
                "wickets": entry_fig.get("wickets", 0),
            }
            for entry_fig in request.get("bowler_figures", [])
        }
        if request.get("bowler_id") and request.get("bowler_legal_balls") is not None:
            bowler_figures[request["bowler_id"]] = {
                "legal": request.get("bowler_legal_balls", 0),
                "attempts": request.get("bowler_legal_balls", 0),
                "conceded": request.get("bowler_runs_conceded", 0),
                "wickets": request.get("bowler_wickets", 0),
            }
        entry = TestEntryState(
            innings_number=innings_number,
            batting_team=team_names.index(batting_team),
            innings_totals=totals,
            score=int(request.get("score", 0)),
            wickets=int(request.get("wickets", 0)),
            legal_balls=legal_balls,
            striker_pos=striker_pos,
            non_striker_pos=non_striker_pos,
            next_batter_pos=min(max(striker_pos, non_striker_pos) + 1, len(batting_order) - 1),
            batter_figures=figures,
            bowler_figures=bowler_figures,
            partnership_runs=int(request.get("partnership_runs", 0)),
            partnership_balls=int(request.get("partnership_balls", 0)),
            current_bowler_id=request.get("current_bowler_id") or request.get("bowler_id"),
            previous_bowler_id=request.get("previous_bowler_id"),
            match_legal_balls_before_innings=(
                int(request["match_legal_balls_before_innings"])
                if request.get("match_legal_balls_before_innings") is not None
                else None
            ),
        )
        return setup, entry

    def _test_single_state(
        self,
        request: dict[str, Any],
        context: InningsContext,
        batting_order: list[str],
        bowling_pool: list[str],
    ) -> Any:
        """One-row TestSimulationState for next-ball prediction."""
        from cricket_predictor.simulator.test_match import TestSimulationState

        route = self._route(request.get("competition") or "test")
        setup, entry = self._test_setup_and_entry(
            {
                **request,
                "batting_order": batting_order,
                "bowling_pool": bowling_pool,
            },
            route,
        )
        state = TestSimulationState(setup, entry, 1, available_balls=np.array([setup.budget_balls]))
        # The ball predictor prepares on the state's contexts; align the
        # single row's context snapshot with the request context.
        state.contexts[state.context_idx[0]] = context
        if state.bowler_idx[0] < 0 and request.get("bowler_id") in bowling_pool:
            state.bowler_idx[0] = bowling_pool.index(request["bowler_id"])
        return state

    def _simulate_test_match(
        self, request: dict[str, Any], route: dict[str, Any], *, n_sims: int, seed: int
    ) -> dict[str, Any]:
        """Win/draw/loss simulation for a multi-day match state."""
        from cricket_predictor.simulator.test_match import (
            simulate_test_match,
        )

        # Multi-day sims are ~2,700 balls: default/cap lower than
        # limited overs unless the caller explicitly asks.
        n_sims = min(n_sims, int(os.environ.get("CRICKET_TEST_MAX_SIMS", "1000")))
        setup, entry = self._test_setup_and_entry(request, route)
        latent_factors = request.get("_latent_factors")
        sim_predictor = route["sim"]
        if latent_factors:
            factors = np.asarray(latent_factors, dtype=np.float64)
            if len(factors) != n_sims:
                rng = np.random.default_rng(seed)
                factors = factors[rng.integers(0, len(factors), size=n_sims)]
            sim_predictor = FactorPredictor(route["sim"], factors, "TEST")
        days = int(setup.scheduled_days or 5)
        with self._sim_slot("test_match", request.get("competition") or "test", n_sims):
            result = simulate_test_match(
                setup,
                sim_predictor,
                self.event_tables.get("TEST", self.event_table),
                entry=entry,
                n_sims=n_sims,
                seed=seed,
                time_budget=self.test_time_budgets.get(days),
                follow_on_rates=self.test_follow_on_rates,
            )
        probabilities = result.probabilities()
        team_names = setup.team_names
        innings_summaries = []
        for innings_index in range(4):
            runs = result.innings_runs[:, innings_index]
            played = runs >= 0
            if not played.any():
                innings_summaries.append(
                    {"innings_number": innings_index + 1, "played_probability": 0.0}
                )
                continue
            teams = result.innings_team[played, innings_index]
            innings_summaries.append(
                {
                    "innings_number": innings_index + 1,
                    "played_probability": float(played.mean()),
                    "batting_team": team_names[int(np.bincount(teams, minlength=2).argmax())],
                    "runs": summarise_distribution(runs[played]),
                    "wickets": summarise_distribution(
                        result.innings_wickets[played, innings_index]
                    ),
                    "declared_probability": float(result.declared[played, innings_index].mean()),
                }
            )
        current = innings_summaries[entry.innings_number - 1]
        response = {
            "model_version": self.model_version,
            "n_sims": n_sims,
            "seed": seed,
            "format": "TEST",
            "innings": {
                "n_sims": n_sims,
                "final_score": current.get("runs"),
                "final_wickets": current.get("wickets"),
            },
            "test_match": {
                "teams": list(team_names),
                "win_draw_loss": {
                    team_names[0]: probabilities["team_0_win"],
                    "draw": probabilities["draw"],
                    team_names[1]: probabilities["team_1_win"],
                    "tie": probabilities["tie"],
                },
                "innings": innings_summaries,
                "follow_on_probability": float(result.follow_on_enforced.mean()),
                "match_legal_balls": summarise_distribution(result.match_legal_balls),
                "assumptions": (
                    f"{days}-day match, 90 overs/day scheduled; remaining "
                    "time sampled from the pre-2025 lost-time distribution "
                    "(rain/bad light), declaration and follow-on policies "
                    "are empirical heuristics. Overs remaining are "
                    "estimated, not known."
                ),
            },
            "state": {k: v for k, v in request.items() if not k.startswith("_")},
        }
        if route.get("format") == "ODI":
            response["weather"] = _weather_block(
                _sanitised_weather(request.get("_weather") or request.get("weather")),
                request.get("_weather_source"),
            )
        if latent_factors:
            response["conditions"] = request.get("_latent_summary")
        return response

    def model_report(self) -> dict[str, Any]:
        from cricket_predictor.api.report_data import ODI_MODEL_REPORT, TEST_MODEL_REPORT

        report = dict(MODEL_REPORT)
        if "odi_pooled" in self._routes and ODI_MODEL_REPORT is not None:
            report["odi"] = ODI_MODEL_REPORT
            report["model_version"] = self.model_version
        if "test_pooled" in self._routes and TEST_MODEL_REPORT is not None:
            report["test"] = TEST_MODEL_REPORT
            report["model_version"] = self.model_version
        return report


def _histogram(values: np.ndarray, bin_width: int) -> list[dict[str, Any]]:
    values = np.asarray(values, dtype=np.float64)
    low = int(np.floor(values.min() / bin_width) * bin_width)
    high = int(np.ceil((values.max() + 1) / bin_width) * bin_width)
    edges = np.arange(low, high + bin_width, bin_width)
    counts, _ = np.histogram(values, bins=edges)
    return [
        {
            "bin_start": int(edges[i]),
            "bin_end": int(edges[i + 1]),
            "probability": float(counts[i] / len(values)),
        }
        for i in range(len(counts))
    ]
