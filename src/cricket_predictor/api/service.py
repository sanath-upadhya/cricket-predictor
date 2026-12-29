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
import os
import threading
from collections import OrderedDict
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from cricket_predictor.api.bundle import check_bundle
from cricket_predictor.api.report_data import MODEL_REPORT, MODEL_VERSION
from cricket_predictor.evaluation.metrics import OUTCOME_CLASSES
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

    def __init__(self, bundle_dir: Path) -> None:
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
        return SnapshotBundle(
            batter={p: self._row(self._batter, p) for p in batting_order},
            bowler={p: self._row(self._bowler, p) for p in bowling_pool},
            matchup={
                (b, w): self._row(self._matchup, (b, w))
                for b in batting_order
                for w in bowling_pool
            },
            venue_team=venue_team,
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
        self.bundle_dir = Path(bundle_dir)
        self.manifest = check_bundle(self.bundle_dir) if predictor is None else {}
        if threads is None:
            threads = int(os.environ.get("CRICKET_TORCH_THREADS", "2"))
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(var, str(threads))

        # Routes: "pooled" (T20, v3+), optionally "ipl" (dual design or
        # v2), and for v5 "odi_pooled" (+ "odi_only" if the ODI gate
        # failed). Each route carries its format for context building.
        self._routes: dict[str, dict[str, Any]] = {}
        if predictor is not None:
            self._routes["pooled"] = {"sim": predictor, "ball": predictor, "format": "T20"}
            if snapshot_provider is not None:
                self._routes["pooled"]["snapshots"] = snapshot_provider
        elif self.manifest.get("bundle_format_version", 2) in (3, 4, 5):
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
                "snapshots": SerializedSnapshots(self.bundle_dir / "state" / "pooled"),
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
                    "snapshots": SerializedSnapshots(self.bundle_dir / "state" / "ipl"),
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
                "snapshots": SerializedSnapshots(self.bundle_dir),
            }
        if predictor is None and self.manifest.get("bundle_format_version", 2) == 5:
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
                    "snapshots": SerializedSnapshots(self.bundle_dir / "state" / route_name),
                }
        default_route = "pooled" if "pooled" in self._routes else "ipl"
        self.sim_predictor = self._routes[default_route]["sim"]
        self.ball_predictor = self._routes[default_route]["ball"]
        if snapshot_provider is None:
            snapshot_provider = self._routes[default_route].get("snapshots")
        if event_table is None:
            event_table = _load_event_table(self.bundle_dir)
        self.event_tables: dict[str, EventTable] = {"T20": event_table}
        if predictor is None and self.manifest.get("bundle_format_version", 2) == 5:
            self.event_tables["ODI"] = _load_event_table(self.bundle_dir, "event_table_odi.npz")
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

    @property
    def supported_competitions(self) -> set[str]:
        return {c["competition_id"] for c in self.metadata.get("competitions", [])}

    def competition_format(self, competition: str) -> str:
        for entry in self.metadata.get("competitions", []):
            if entry["competition_id"] == competition:
                return entry.get("format", "T20")
        from cricket_predictor.competitions import format_of

        return format_of(competition)

    def _route(self, competition: str) -> dict[str, Any]:
        if competition not in self.supported_competitions:
            raise ValueError(
                f"Competition {competition!r} is not supported by the served bundle "
                f"(supported: {sorted(self.supported_competitions)})"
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
        )
        from cricket_predictor.competitions import (
            FORMAT_MAX_BOWLER_OVERS,
            FORMAT_OVERS,
            rules_version_for,
        )

        match_format = route.get("format", "T20")
        scheduled_overs = FORMAT_OVERS[match_format]
        total_overs = innings_overs if innings_overs else scheduled_overs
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
            total_legal_balls=int(round(total_overs * 6)),
            max_bowler_overs=FORMAT_MAX_BOWLER_OVERS[match_format],
            match_format=match_format,
            overs_per_innings=scheduled_overs,
            bowling_plan=bowling_plan,
            snapshot=bundle,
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
        batting_order = self._order_with(
            request["batting_team"],
            [request["striker_id"], request["non_striker_id"]],
            competition=competition,
        )
        bowling_pool = self._pool_with(
            request["bowling_team"], [request["bowler_id"]], competition=competition
        )
        legal_balls = request["over"] * 6 + request["ball_in_over"]
        from cricket_predictor.competitions import FORMAT_OVERS

        scheduled = FORMAT_OVERS[route.get("format", "T20")]
        plan = None
        if legal_balls % 6 == 0:
            plan = tuple(
                request["bowler_id"] if over == request["over"] else None
                for over in range(scheduled)
            )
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
        )
        initial = InitialState(
            score=request["score"],
            wickets=request["wickets"],
            legal_balls=legal_balls,
            striker_pos=0,
            non_striker_pos=1,
            next_batter_pos=min(2 + request["wickets"], 10),
            batter_figures={
                0: {
                    "balls": request.get("striker_balls", 0),
                    "runs": request.get("striker_runs", 0),
                },
                1: {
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
        state = SimulationState([context], [1], [initial])
        ball_predictor = route["ball"]
        with self._ball_lock:
            prepare = getattr(ball_predictor, "prepare", None)
            if callable(prepare):
                prepare([context])
            state.ensure_bowler(np.array([0]))
            probabilities = np.asarray(
                ball_predictor.predict(state, np.array([0])), dtype=np.float64
            )[0]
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
        route = self._route(store.matches[order]["competition"])
        with self._sim_lock:
            cached = self._whatif_cache.get(key)
            if cached is not None:
                return cached
            result = run_whatif(
                store,
                route["sim"],
                self._event_table_for(store.matches[order]["competition"]),
                match_id=request["match_id"],
                innings_number=int(request.get("innings", 1)),
                branch_index=int(request.get("branch_index", 0)),
                edit=dict(request.get("edit") or {}),
                n_sims=int(request.get("n_sims", DEFAULT_SIMS)),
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
        with self._sim_lock:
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
                    except Exception:  # DP must never break simulation
                        candidate = None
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
        if latent_factors:
            response["conditions"] = request.get("_latent_summary")
        self._sim_cache.put(key, response)
        return response

    def model_report(self) -> dict[str, Any]:
        from cricket_predictor.api.report_data import ODI_MODEL_REPORT

        report = dict(MODEL_REPORT)
        if "odi_pooled" in self._routes and ODI_MODEL_REPORT is not None:
            report["odi"] = ODI_MODEL_REPORT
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
