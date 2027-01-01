"""Monte Carlo innings simulator: vectorised state machine (Milestone 5).

A batch of simulations is stepped delivery by delivery with NumPy. Each
simulation belongs to an :class:`InningsContext` (teams, venue, batting
order, bowling pool/plan, target, prior-match snapshot bundle); many
contexts can be simulated in one batch, which is how historical replay
batches whole innings together.

Delivery generation is two-stage, matching the Milestone 3/4 target:

1. A predictor returns probabilities over the 10 simplified outcome
   classes (``0``-``6``, ``wicket``, ``wide``, ``no_ball``) for the active
   simulations.
2. A detailed event (runs breakdown, extras, dismissal, strike crossing)
   is sampled from the empirical conditional distribution of that class
   in pre-2025 deliveries (:class:`EventTable`), so co-occurring events
   the simplified class folds together — a wide that stumps the batter, a
   no-ball hit for four, a run out with runs completed — occur at their
   historical rates. The conditional-head model of PLAN.md Section 5
   remains deferred; this empirical layer is its simulator-side stand-in.

Rules implemented: strike rotation on crossing runs and at over end,
wides/no-balls not legal, innings ends at 10 wickets / allocated legal
balls / target reached (mid-over stop), scores level at the end of a
chase is a tie (no super over), bowler allocation limit and no
consecutive overs (validated in supplied plans, enforced by the default
policy), next batter in order. Retired hurt and Impact Player
substitutions are deferred: retired-hurt deliveries are excluded from the
event table (15 in pre-2025 data) and the batting order is fixed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import polars as pl

from cricket_predictor.competitions import ALL_PHASES, format_of
from cricket_predictor.competitions import phase_for_over as _phase_for_over
from cricket_predictor.evaluation.metrics import OUTCOME_CLASSES, encode_outcomes
from cricket_predictor.logs import log_event
from cricket_predictor.simulator.snapshots import SnapshotBundle

logger = logging.getLogger("cricket_predictor.simulator")

SEQUENCE_LENGTH = 12
PAD_OUTCOME_INDEX = len(OUTCOME_CLASSES)
# GRU sequence phase slots (width fixed by trained checkpoints). The ODI
# "consolidation" phase maps onto the "middle" slot in the sequence; the
# tabular phase feature keeps all four ODI categories.
PHASES: tuple[str, ...] = ("powerplay", "middle", "death")
ALL_PHASE_LABELS: tuple[str, ...] = ALL_PHASES

_BOWLER_WICKET_KINDS = {"bowled", "caught", "caught and bowled", "lbw", "stumped", "hit wicket"}

# Detailed-event fields carried through the state machine.
EVENT_FIELDS: tuple[str, ...] = (
    "runs_total",
    "runs_batter",
    "runs_extras",
    "conceded",
    "legal",
    "wide",
    "no_ball",
    "wicket",
    "bowler_wicket",
    "striker_dismissed",
    "non_striker_dismissed",
    "crossed",
)


def report_invalid_output(problem: str) -> None:
    """Log a model fault: callers only see a ValueError, like bad input."""
    log_event(
        logger,
        logging.ERROR,
        "model.invalid_output",
        "model returned unusable probabilities",
        operation="simulate",
        problem=problem,
    )


def phase_for_over(over_index: int, match_format: str = "T20") -> str:
    """Phase label from the 0-based over index, per format."""
    return _phase_for_over(match_format, over_index)


def sequence_phase(phase: str) -> str:
    """Map a phase label onto the fixed GRU sequence slots.

    ODI consolidation -> middle; multi-day new_ball -> powerplay slot,
    old_ball -> death slot (Milestone 13). The tabular phase feature
    keeps the true label.
    """
    return {
        "consolidation": "middle",
        "new_ball": "powerplay",
        "old_ball": "death",
    }.get(phase, phase)


# ---------------------------------------------------------------------------
# Detailed events conditional on the simplified outcome class
# ---------------------------------------------------------------------------


class EventTable:
    """Empirical detailed events grouped by simplified outcome class.

    Sampling draws a whole historical delivery from the class, preserving
    the joint distribution of runs, extras, dismissal and strike crossing
    within the class. ``conditional_probabilities`` exposes the implied
    distribution over distinct events (rows sum to 1 per class).
    """

    def __init__(self, events_by_class: dict[int, dict[str, np.ndarray]]) -> None:
        missing = [
            OUTCOME_CLASSES[i] for i in range(len(OUTCOME_CLASSES)) if i not in events_by_class
        ]
        if missing:
            raise ValueError(f"Event table is missing outcome classes: {missing}")
        self._events = events_by_class
        self.counts = {
            OUTCOME_CLASSES[i]: len(events_by_class[i]["runs_total"]) for i in events_by_class
        }

    @classmethod
    def from_deliveries(
        cls,
        deliveries: pl.DataFrame,
        max_season_start_year: int = 2024,
        max_match_date=None,
    ) -> EventTable:
        """Build from canonical deliveries in seasons up to the given year.

        Super-over deliveries and retired-hurt deliveries are excluded
        (the simulator does not model either). Strike crossing is derived
        from the actual next delivery of the innings, so run-out crossing
        behaviour is empirical rather than assumed from run parity.
        """
        if max_match_date is not None:
            # Calendar cutoff (pooled competitions straddle new year).
            frame = deliveries.filter(
                (~pl.col("is_super_over")) & (pl.col("match_date") < max_match_date)
            )
        else:
            frame = deliveries.filter(
                (~pl.col("is_super_over"))
                & (
                    pl.col("season").str.slice(0, 4).cast(pl.Int64, strict=False)
                    <= max_season_start_year
                )
            )
        frame = frame.sort(["match_id", "innings_index", "delivery_index_in_innings"])
        columns = {
            name: frame[name].to_numpy()
            for name in (
                "innings_index",
                "legal_balls_before_in_over",
                "runs_batter",
                "runs_extras",
                "runs_total",
                "extras_byes",
                "extras_leg_byes",
                "extras_penalty",
                "is_wide",
                "is_no_ball",
                "is_legal_delivery",
            )
        }
        match_ids = frame["match_id"].to_list()
        striker_ids = frame["striker_id"].to_list()
        non_striker_ids = frame["non_striker_id"].to_list()
        kinds_list = frame["dismissal_kinds"].to_list()
        players_out_list = frame["players_out_ids"].to_list()

        grouped: dict[int, dict[str, list[int]]] = {
            i: {name: [] for name in EVENT_FIELDS} for i in range(len(OUTCOME_CLASSES))
        }
        for position in range(frame.height):
            kinds = kinds_list[position] or []
            if "retired hurt" in kinds:
                continue
            players_out = players_out_list[position] or []
            striker_dismissed = striker_ids[position] in players_out
            non_striker_dismissed = non_striker_ids[position] in players_out
            wicket = any(kind != "retired hurt" for kind in kinds)
            over_end = bool(columns["is_legal_delivery"][position]) and (
                columns["legal_balls_before_in_over"][position] == 5
            )
            row = {
                "match_id": match_ids[position],
                "innings_index": columns["innings_index"][position],
                "striker_id": striker_ids[position],
                "non_striker_id": non_striker_ids[position],
                "runs_batter": int(columns["runs_batter"][position]),
                "extras_byes": int(columns["extras_byes"][position] or 0),
                "extras_leg_byes": int(columns["extras_leg_byes"][position] or 0),
            }
            next_row = None
            if position + 1 < frame.height:
                next_row = {
                    "match_id": match_ids[position + 1],
                    "innings_index": columns["innings_index"][position + 1],
                    "striker_id": striker_ids[position + 1],
                }
            crossed = cls._derive_crossed(
                next_row, row, striker_dismissed, non_striker_dismissed, wicket, over_end
            )
            runs_total = int(columns["runs_total"][position])
            conceded = (
                runs_total
                - int(columns["extras_byes"][position] or 0)
                - int(columns["extras_leg_byes"][position] or 0)
                - int(columns["extras_penalty"][position] or 0)
            )
            if columns["is_wide"][position]:
                outcome = "wide"
            elif columns["is_no_ball"][position]:
                outcome = "no_ball"
            elif wicket:
                outcome = "wicket"
            else:
                outcome = str(min(runs_total, 6))
            event = {
                "runs_total": runs_total,
                "runs_batter": int(columns["runs_batter"][position]),
                "runs_extras": int(columns["runs_extras"][position]),
                "conceded": conceded,
                "legal": int(bool(columns["is_legal_delivery"][position])),
                "wide": int(bool(columns["is_wide"][position])),
                "no_ball": int(bool(columns["is_no_ball"][position])),
                "wicket": int(wicket),
                "bowler_wicket": int(any(kind in _BOWLER_WICKET_KINDS for kind in kinds)),
                "striker_dismissed": int(striker_dismissed),
                "non_striker_dismissed": int(non_striker_dismissed),
                "crossed": int(crossed),
            }
            bucket = grouped[encode_outcomes([outcome])[0]]
            for name in EVENT_FIELDS:
                bucket[name].append(event[name])
        return cls(
            {
                class_index: {
                    name: np.array(values, dtype=np.int16) for name, values in bucket.items()
                }
                for class_index, bucket in grouped.items()
            }
        )

    @staticmethod
    def _derive_crossed(
        next_row: dict[str, Any] | None,
        row: dict[str, Any],
        striker_dismissed: bool,
        non_striker_dismissed: bool,
        wicket: bool,
        over_end: bool,
    ) -> bool:
        """Whether the batters crossed on this delivery, from the next ball.

        Falls back to run parity when the innings ends on this delivery
        (crossing is then irrelevant to the simulation).
        """
        parity = bool(
            (row["runs_batter"] + (row["extras_byes"] or 0) + (row["extras_leg_byes"] or 0)) % 2
        )
        if next_row is None:
            return parity
        nxt = next_row
        if nxt["match_id"] != row["match_id"] or nxt["innings_index"] != row["innings_index"]:
            return parity
        next_striker = nxt["striker_id"]
        if striker_dismissed:
            crossed = next_striker == row["non_striker_id"]
        elif non_striker_dismissed:
            crossed = next_striker != row["striker_id"]
        elif wicket:
            # Dismissal of a player who is neither striker nor non-striker
            # does not occur in this data; parity is the safe fallback.
            return parity
        else:
            crossed = next_striker != row["striker_id"]
        # Ends swap after a completed over, flipping the inference.
        return (not crossed) if over_end else crossed

    @classmethod
    def canonical(cls) -> EventTable:
        """One deterministic event per class (tests and smoke demos)."""
        events: dict[int, dict[str, np.ndarray]] = {}
        for class_index, name in enumerate(OUTCOME_CLASSES):
            event = {field_name: 0 for field_name in EVENT_FIELDS}
            if name.isdigit():
                runs = int(name)
                event.update(
                    runs_total=runs,
                    runs_batter=runs,
                    conceded=runs,
                    legal=1,
                    crossed=runs % 2,
                )
            elif name == "wicket":
                event.update(legal=1, wicket=1, bowler_wicket=1, striker_dismissed=1)
            elif name == "wide":
                event.update(runs_total=1, runs_extras=1, conceded=1, wide=1)
            elif name == "no_ball":
                event.update(runs_total=1, runs_extras=1, conceded=1, no_ball=1)
            events[class_index] = {
                field_name: np.array([value], dtype=np.int16) for field_name, value in event.items()
            }
        return cls(events)

    def conditional_probabilities(self, class_index: int) -> dict[tuple[int, ...], float]:
        """Distribution over distinct detailed events within a class."""
        bucket = self._events[class_index]
        matrix = np.column_stack([bucket[name] for name in EVENT_FIELDS])
        unique, counts = np.unique(matrix, axis=0, return_counts=True)
        return {
            tuple(int(v) for v in row): float(count / counts.sum())
            for row, count in zip(unique, counts, strict=True)
        }

    def sample(self, classes: np.ndarray, rng: np.random.Generator) -> dict[str, np.ndarray]:
        """Sample one detailed event per requested outcome class."""
        sampled = {name: np.empty(len(classes), dtype=np.int16) for name in EVENT_FIELDS}
        for class_index in range(len(OUTCOME_CLASSES)):
            mask = classes == class_index
            count = int(mask.sum())
            if count == 0:
                continue
            bucket = self._events[class_index]
            picks = rng.integers(0, len(bucket["runs_total"]), size=count)
            for name in EVENT_FIELDS:
                sampled[name][mask] = bucket[name][picks]
        return sampled

    def sample_with_uniforms(
        self, classes: np.ndarray, uniforms: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Sample detailed events from supplied uniforms (common random numbers).

        ``uniforms[i]`` in [0, 1) selects the event within its class, so
        two branches fed the same uniform for the same simulation index
        draw the same detailed event whenever they draw the same class.
        """
        sampled = {name: np.empty(len(classes), dtype=np.int16) for name in EVENT_FIELDS}
        for class_index in range(len(OUTCOME_CLASSES)):
            mask = classes == class_index
            if not mask.any():
                continue
            bucket = self._events[class_index]
            size = len(bucket["runs_total"])
            picks = np.minimum((uniforms[mask] * size).astype(np.int64), size - 1)
            for name in EVENT_FIELDS:
                sampled[name][mask] = bucket[name][picks]
        return sampled


# ---------------------------------------------------------------------------
# Contexts and initial states
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InningsContext:
    """Everything fixed about an innings being simulated.

    ``bowling_plan`` is the bowler ID per over index (entries may be
    ``None`` to fall back to the default policy for that over; a plan
    shorter than the innings is extended by the policy, which is how
    historical replay handles overs beyond the actual innings end).
    ``snapshot`` carries the prior-match feature bundle the model
    predictors need; the phase baseline does not require it.
    """

    batting_team: str
    bowling_team: str
    batting_order: tuple[str, ...]
    bowling_pool: tuple[str, ...]
    competition: str = "ipl"
    venue_id: str | None = None
    season_start_year: int = 2025
    rules_version: str = "2024"
    toss_decision: str | None = None
    batting_team_won_toss: bool = False
    innings_number: int = 1
    target_runs: int | None = None
    total_legal_balls: int = 120
    max_bowler_overs: int = 4
    # Format ("T20"/"ODI"); defaults from the competition registry.
    # ``overs_per_innings`` is the scheduled innings length (50 for ODI)
    # even when ``total_legal_balls`` is shorter (rain-shortened chase).
    match_format: str | None = None
    overs_per_innings: int | None = None
    # Multi-day context (Milestone 13): scheduled days and completed
    # innings totals (team/runs/wickets/legal_balls dicts) so the
    # assembler can rebuild TEST_EXTRA_COLUMNS for simulated states.
    # ``match_legal_balls_before_innings`` is legal balls bowled in the
    # match before this innings; the Test simulator updates per-row
    # values through SimulationState.test_rows instead.
    scheduled_days: int = 0
    innings_totals: tuple[dict[str, Any], ...] = ()
    match_legal_balls_before_innings: int = 0
    bowling_plan: tuple[str | None, ...] | None = None
    bowler_priority: tuple[str, ...] | None = None
    # Milestone 14 remaining-resource context. The feature XIs are
    # separable from the simulation order/pool: service/live simulate
    # with a 5-6 bowler pool, but rem_bowl_* allocation is trained
    # over the full XI. ``batting_xi`` defaults to the batting order,
    # ``bowling_xi`` to the bowling pool. Known flags distinguish an
    # exact XI from an estimated one (last-seen/squad XI), matching
    # the builder's masking augmentation. ``appeared_batter_ids``
    # overrides the appeared set derived from next_batter_pos (live
    # entry where the order is synthesised); ``bowler_legal_balls_xi``
    # carries entry legal-ball figures for XI bowlers outside the
    # simulation pool (innings figures, match figures for Test).
    batting_xi: tuple[str, ...] | None = None
    bowling_xi: tuple[str, ...] | None = None
    batting_xi_known: bool = True
    bowling_xi_known: bool = True
    appeared_batter_ids: tuple[str, ...] | None = None
    bowler_legal_balls_xi: tuple[tuple[str, int], ...] = ()
    snapshot: SnapshotBundle | None = None
    match_id: str | None = None
    match_date: str | None = None
    # Milestone 14 ODI morning weather: the 18 match-level values
    # (enrichment.weather ODI_MATCH_WEATHER_COLUMNS), or None when
    # unavailable (wx_available=0 + train-median imputation). Only the
    # ODI route consumes it; interactions are derived in the assembler
    # from innings_number, exactly as in training.
    weather: dict[str, float] | None = None

    def __post_init__(self) -> None:
        if self.match_format is None:
            object.__setattr__(self, "match_format", format_of(self.competition))
        if self.overs_per_innings is None:
            object.__setattr__(
                self,
                "overs_per_innings",
                {"ODI": 50, "TEST": 0}.get(self.match_format or "T20", 20),
            )
        if self.match_format == "TEST" and not self.scheduled_days:
            from cricket_predictor.competitions import scheduled_days_of

            object.__setattr__(self, "scheduled_days", scheduled_days_of(self.competition) or 5)
        if self.batting_xi is None:
            object.__setattr__(self, "batting_xi", tuple(self.batting_order[:11]))
        if self.bowling_xi is None:
            object.__setattr__(self, "bowling_xi", tuple(self.bowling_pool[:11]))
        if len(self.batting_order) < 2 or len(set(self.batting_order)) != len(self.batting_order):
            raise ValueError("batting_order must contain at least two unique player IDs")
        if not self.bowling_pool or len(set(self.bowling_pool)) != len(self.bowling_pool):
            raise ValueError("bowling_pool must contain unique player IDs")
        if self.total_legal_balls <= 0 or self.total_legal_balls % 6 != 0:
            raise ValueError("total_legal_balls must be a positive multiple of 6")
        if self.bowling_plan is not None:
            unknown = {b for b in self.bowling_plan if b is not None} - set(self.bowling_pool)
            if unknown:
                raise ValueError(f"bowling_plan bowlers not in pool: {sorted(unknown)}")

    @property
    def total_overs(self) -> int:
        return self.total_legal_balls // 6


@dataclass
class InitialState:
    """Mid-innings entry point; defaults describe the innings start.

    Figures are dicts keyed by batting-order position (batters) or bowler
    ID (bowlers). Recent-ball histories (previous 6/12 summaries and the
    GRU sequence) start empty unless supplied, so a mid-innings entry
    without them approximates those features as no recent balls.
    """

    score: int = 0
    wickets: int = 0
    legal_balls: int = 0
    striker_pos: int = 0
    non_striker_pos: int = 1
    next_batter_pos: int = 2
    batter_figures: dict[int, dict[str, int]] = field(default_factory=dict)
    bowler_figures: dict[str, dict[str, int]] = field(default_factory=dict)
    partnership_runs: int = 0
    partnership_balls: int = 0
    current_bowler_id: str | None = None
    previous_bowler_id: str | None = None
    bowler_spell_legal_balls: dict[str, int] = field(default_factory=dict)
    bowler_overs_since_last_bowled: dict[str, int | None] = field(default_factory=dict)
    batter_recent: dict[int, list[tuple[int, int, int]]] = field(default_factory=dict)
    bowler_recent: dict[str, list[tuple[int, int, int]]] = field(default_factory=dict)
    sequence: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Bowling schedule: supplied plan validated, gaps filled by policy
# ---------------------------------------------------------------------------


def bowling_schedule(
    context: InningsContext,
    initial_bowler_legal_balls: dict[str, int],
    start_over: int,
    previous_bowler_id: str | None,
    current_bowler_id: str | None = None,
) -> list[str]:
    """Bowler ID for every over from ``start_over`` to the innings end.

    Supplied plan entries are validated (allocation limit including
    initial figures, no consecutive overs). Missing entries are filled by
    a rotation heuristic: among eligible bowlers (allocation remaining,
    not the previous over, and leaving a feasible schedule), pick the one
    with fewest overs bowled, breaking ties by ``bowler_priority`` (or
    pool order). With five bowlers this cycles each to four overs.
    """
    pool = list(context.bowling_pool)
    priority = list(context.bowler_priority or pool)
    rank = {
        bowler: priority.index(bowler) if bowler in priority else len(priority) for bowler in pool
    }
    max_legal = context.max_bowler_overs * 6
    legal_bowled = {bowler: initial_bowler_legal_balls.get(bowler, 0) for bowler in pool}
    plan = context.bowling_plan or ()
    schedule: list[str] = []
    previous = previous_bowler_id
    for over in range(start_over, context.total_overs):
        planned = plan[over] if over < len(plan) else None
        if over == start_over and current_bowler_id is not None:
            planned = current_bowler_id
        if planned is not None:
            continuing_current = over == start_over and planned == current_bowler_id
            if planned == previous and not continuing_current:
                raise ValueError(f"Bowler {planned} bowls consecutive overs at over {over + 1}")
            if legal_bowled[planned] >= max_legal:
                raise ValueError(f"Bowler {planned} exceeds allocation at over {over + 1}")
            chosen = planned
        else:
            remaining_overs = context.total_overs - over
            eligible = [
                bowler
                for bowler in pool
                if bowler != previous
                and legal_bowled[bowler] < max_legal
                and _schedule_feasible(pool, legal_bowled, max_legal, remaining_overs - 1, bowler)
            ]
            if not eligible:
                raise ValueError(
                    "No eligible bowler: pool too small for allocation/consecutive rules"
                )
            chosen = min(eligible, key=lambda b: (legal_bowled[b] // 6, rank[b]))
        schedule.append(chosen)
        # Credit the full over up front: legal balls per bowler are
        # deterministic even if the innings ends mid-over. A bowler
        # continuing a part-bowled over is credited only its remainder.
        if over == start_over and chosen == current_bowler_id and legal_bowled[chosen] % 6:
            legal_bowled[chosen] += 6 - legal_bowled[chosen] % 6
        else:
            legal_bowled[chosen] = min(legal_bowled[chosen] + 6, max_legal)
        previous = chosen
    return schedule


def _schedule_feasible(
    pool: list[str],
    legal_bowled: dict[str, int],
    max_legal: int,
    overs_after: int,
    chosen: str,
) -> bool:
    """Whether the overs after ``chosen`` can still be allocated."""
    if overs_after <= 0:
        return True
    capacity = 0
    for bowler in pool:
        bowled = legal_bowled[bowler] + (6 if bowler == chosen else 0)
        capacity += max(0, (max_legal - bowled) // 6)
    if capacity < overs_after:
        return False
    # No-consecutive: bowlers other than `chosen` must cover at least
    # ceil(overs_after / 2) of the remaining overs in the worst pattern,
    # and `chosen` can take at most floor(overs_after / 2).
    others_capacity = capacity - max(0, (max_legal - legal_bowled[chosen] - 6) // 6)
    return others_capacity >= (overs_after + 1) // 2


# ---------------------------------------------------------------------------
# Vectorised simulation state
# ---------------------------------------------------------------------------

_BATTER_FIG_FIELDS = ("balls", "runs", "fours", "sixes", "dots")
_BOWLER_FIG_FIELDS = (
    "attempts",
    "legal",
    "conceded",
    "wickets",
    "dots",
    "fours",
    "sixes",
    "wides",
    "no_balls",
)


class SimulationState:
    """NumPy state for a batch of simulations across one or more contexts."""

    def __init__(
        self,
        contexts: list[InningsContext],
        sims_per_context: list[int],
        initial_states: list[InitialState] | None = None,
    ) -> None:
        if len(contexts) != len(sims_per_context):
            raise ValueError("contexts and sims_per_context must align")
        self.contexts = contexts
        # Optional per-row chase target (what-if innings-1 branches set a
        # different target per simulation); NaN falls back to the context.
        self.target_override: np.ndarray | None = None
        self.initial_states = initial_states or [InitialState() for _ in contexts]
        self.max_batters = max(len(c.batting_order) for c in contexts)
        self.max_bowlers = max(len(c.bowling_pool) for c in contexts)
        # Optional per-row multi-day context (Milestone 13): dict of
        # TEST_EXTRA_COLUMNS arrays maintained by the Test match
        # simulator; the assembler falls back to context-derived values.
        self.test_rows: dict[str, np.ndarray] | None = None
        self.context_idx = np.repeat(
            np.arange(len(contexts), dtype=np.int32), np.array(sims_per_context)
        )
        n = len(self.context_idx)
        self.n = n
        self.score = np.zeros(n, dtype=np.int32)
        self.wickets = np.zeros(n, dtype=np.int16)
        self.legal_balls = np.zeros(n, dtype=np.int16)
        self.striker_pos = np.zeros(n, dtype=np.int16)
        self.non_striker_pos = np.ones(n, dtype=np.int16)
        self.next_batter_pos = np.full(n, 2, dtype=np.int16)
        self.partnership_runs = np.zeros(n, dtype=np.int32)
        self.partnership_balls = np.zeros(n, dtype=np.int16)
        self.batter_fig = np.zeros((n, self.max_batters, len(_BATTER_FIG_FIELDS)), dtype=np.int32)
        self.batter_dismissed = np.zeros((n, self.max_batters), dtype=bool)
        self.batter_recent_buffer = np.zeros(
            (n, self.max_batters, SEQUENCE_LENGTH, 3), dtype=np.int16
        )
        self.batter_prev6 = np.zeros((n, self.max_batters, 3), dtype=np.int32)
        self.batter_prev12 = np.zeros((n, self.max_batters, 3), dtype=np.int32)
        self.bowler_fig = np.zeros((n, self.max_bowlers, len(_BOWLER_FIG_FIELDS)), dtype=np.int32)
        self.bowler_recent_buffer = np.zeros(
            (n, self.max_bowlers, SEQUENCE_LENGTH, 3), dtype=np.int16
        )
        self.bowler_prev6 = np.zeros((n, self.max_bowlers, 3), dtype=np.int32)
        self.bowler_prev12 = np.zeros((n, self.max_bowlers, 3), dtype=np.int32)
        self.bowler_spell_legal = np.zeros((n, self.max_bowlers), dtype=np.int16)
        self.bowler_overs_since = np.full((n, self.max_bowlers), -1, dtype=np.int16)
        self.bowler_last_over = np.full((n, self.max_bowlers), -1, dtype=np.int16)
        self.bowler_idx = np.full(n, -1, dtype=np.int16)
        self.attempts = np.zeros(n, dtype=np.int32)
        self.active = np.ones(n, dtype=bool)
        # Previous-12 sequence for the GRU, oldest first, left-padded.
        self.seq_outcome = np.full((n, SEQUENCE_LENGTH), PAD_OUTCOME_INDEX, dtype=np.int64)
        self.seq_numeric = np.zeros((n, SEQUENCE_LENGTH, 6), dtype=np.float32)
        self.seq_striker_pos = np.full((n, SEQUENCE_LENGTH), -1, dtype=np.int16)
        self.seq_bowler_idx = np.full((n, SEQUENCE_LENGTH), -1, dtype=np.int16)
        self.seq_len = np.zeros(n, dtype=np.int16)

        self.schedules: list[list[int]] = []
        self.schedule_start_over: list[int] = []
        offset = 0
        for context, count, initial in zip(
            contexts, sims_per_context, self.initial_states, strict=True
        ):
            rows = slice(offset, offset + count)
            self._initialise_context(context, initial, rows)
            offset += count
        self.initial_score = self.score.copy()
        self.initial_wickets = self.wickets.copy()
        self.initial_batter_runs = self.batter_fig[:, :, 1].copy()
        self.initial_bowler_wickets = self.bowler_fig[:, :, 3].copy()
        self.initial_bowler_conceded = self.bowler_fig[:, :, 2].copy()

    def _initialise_context(
        self, context: InningsContext, initial: InitialState, rows: slice
    ) -> None:
        if initial.wickets >= 10 or initial.legal_balls >= context.total_legal_balls:
            raise ValueError("Initial state is already a completed innings")
        if context.target_runs is not None and initial.score >= context.target_runs:
            raise ValueError("Initial state has already reached the target")
        if initial.striker_pos == initial.non_striker_pos:
            raise ValueError("Striker and non-striker positions must differ")
        self.score[rows] = initial.score
        self.wickets[rows] = initial.wickets
        self.legal_balls[rows] = initial.legal_balls
        self.striker_pos[rows] = initial.striker_pos
        self.non_striker_pos[rows] = initial.non_striker_pos
        self.next_batter_pos[rows] = initial.next_batter_pos
        self.partnership_runs[rows] = initial.partnership_runs
        self.partnership_balls[rows] = initial.partnership_balls
        for position, figures in initial.batter_figures.items():
            for j, name in enumerate(_BATTER_FIG_FIELDS):
                self.batter_fig[rows, position, j] = figures.get(name, 0)
        for position, history in initial.batter_recent.items():
            self._seed_recent_history(
                self.batter_recent_buffer[rows, position],
                self.batter_prev6[rows, position],
                self.batter_prev12[rows, position],
                history,
                int(self.batter_fig[rows.start, position, 0]),
            )
        bowler_index = {bowler: i for i, bowler in enumerate(context.bowling_pool)}
        initial_legal: dict[str, int] = {}
        for bowler_id, figures in initial.bowler_figures.items():
            idx = bowler_index[bowler_id]
            for j, name in enumerate(_BOWLER_FIG_FIELDS):
                self.bowler_fig[rows, idx, j] = figures.get(name, 0)
            initial_legal[bowler_id] = figures.get("legal", 0)
            self.bowler_spell_legal[rows, idx] = initial.bowler_spell_legal_balls.get(bowler_id, 0)
            overs_since = initial.bowler_overs_since_last_bowled.get(bowler_id)
            self.bowler_overs_since[rows, idx] = -1 if overs_since is None else overs_since
        for bowler_id, history in initial.bowler_recent.items():
            idx = bowler_index[bowler_id]
            self._seed_recent_history(
                self.bowler_recent_buffer[rows, idx],
                self.bowler_prev6[rows, idx],
                self.bowler_prev12[rows, idx],
                history,
                int(self.bowler_fig[rows.start, idx, 0]),
            )
        start_over = initial.legal_balls // 6
        schedule_ids = bowling_schedule(
            context,
            initial_legal,
            start_over,
            initial.previous_bowler_id,
            current_bowler_id=initial.current_bowler_id if initial.legal_balls % 6 else None,
        )
        self.schedules.append([bowler_index[bowler] for bowler in schedule_ids])
        self.schedule_start_over.append(start_over)
        if initial.current_bowler_id is not None and initial.legal_balls % 6:
            idx = bowler_index[initial.current_bowler_id]
            self.bowler_idx[rows] = idx
            self.bowler_last_over[rows, idx] = start_over
        for step in initial.sequence[-SEQUENCE_LENGTH:]:
            self._append_sequence_rows(
                rows,
                outcome=encode_outcomes([step["outcome"]])[0],
                runs_total=step.get("runs_total", 0),
                wicket=bool(step.get("wicket", False)),
                legal=bool(step.get("legal", True)),
                striker_pos=step.get("striker_pos", initial.striker_pos),
                bowler_idx=bowler_index.get(step.get("bowler_id"), -1),
                phase=step.get("phase", phase_for_over(start_over, context.match_format or "T20")),
            )

    @staticmethod
    def _seed_recent_history(
        buffer: np.ndarray,
        prev6: np.ndarray,
        prev12: np.ndarray,
        history: list[tuple[int, int, int]],
        total_count: int,
    ) -> None:
        """Seed recent-ball buffers from supplied history (oldest first).

        ``history`` holds the most recent entries; ``total_count`` is the
        player's balls faced / attempts from their figures, which fixes
        the circular-buffer positions so future appends expire correctly.
        """
        entries = history[-SEQUENCE_LENGTH:]
        if not entries:
            return
        first_index = total_count - len(entries)
        for offset, entry in enumerate(entries):
            buffer[:, (first_index + offset) % SEQUENCE_LENGTH, :] = entry
        prev6[:] = np.sum(np.array(entries[-6:], dtype=np.int32), axis=0)
        prev12[:] = np.sum(np.array(entries, dtype=np.int32), axis=0)

    def _append_sequence_rows(
        self,
        rows: slice,
        outcome: int,
        runs_total: int,
        wicket: bool,
        legal: bool,
        striker_pos: int,
        bowler_idx: int,
        phase: str,
    ) -> None:
        numeric = np.zeros(6, dtype=np.float32)
        numeric[0] = min(max(runs_total, 0), 9) / 6.0
        numeric[1] = float(wicket)
        numeric[2] = float(legal)
        phase = sequence_phase(phase)
        if phase in PHASES:
            numeric[3 + PHASES.index(phase)] = 1.0
        self.seq_outcome[rows, :-1] = self.seq_outcome[rows, 1:]
        self.seq_outcome[rows, -1] = outcome
        self.seq_numeric[rows, :-1] = self.seq_numeric[rows, 1:]
        self.seq_numeric[rows, -1] = numeric
        self.seq_striker_pos[rows, :-1] = self.seq_striker_pos[rows, 1:]
        self.seq_striker_pos[rows, -1] = striker_pos
        self.seq_bowler_idx[rows, :-1] = self.seq_bowler_idx[rows, 1:]
        self.seq_bowler_idx[rows, -1] = bowler_idx
        self.seq_len[rows] = np.minimum(self.seq_len[rows] + 1, SEQUENCE_LENGTH)

    def context_arrays(self, name: str) -> np.ndarray:
        """Per-simulation context attribute (numeric contexts only)."""
        values = np.array([getattr(c, name) for c in self.contexts], dtype=np.float64)
        return values[self.context_idx]

    def ensure_bowler(self, active_idx: np.ndarray) -> None:
        """Select the current over's bowler, updating spell bookkeeping."""
        over = (self.legal_balls[active_idx] // 6).astype(np.int64)
        desired = np.empty(len(active_idx), dtype=np.int64)
        for context_index, schedule in enumerate(self.schedules):
            mask = self.context_idx[active_idx] == context_index
            if not mask.any():
                continue
            schedule_array = np.array(schedule, dtype=np.int64)
            positions = over[mask] - self.schedule_start_over[context_index]
            desired[mask] = schedule_array[np.clip(positions, 0, len(schedule) - 1)]
        changed = self.bowler_idx[active_idx] != desired
        if changed.any():
            rows = active_idx[changed]
            bowlers = desired[changed]
            overs = over[changed]
            last_over = self.bowler_last_over[rows, bowlers]
            first_over = last_over < 0
            # Mid-innings entry: a bowler with supplied figures/spell who
            # has not bowled yet in this simulation keeps the supplied
            # spell and overs-since values on first selection.
            has_history = self.bowler_fig[rows, bowlers, 0] > 0
            gap = overs - last_over
            overs_since = np.where(first_over, -1, gap - 1)
            keep_supplied = first_over & has_history
            self.bowler_overs_since[rows[~keep_supplied], bowlers[~keep_supplied]] = overs_since[
                ~keep_supplied
            ]
            reset_spell = (first_over & ~has_history) | ((~first_over) & (gap > 2))
            self.bowler_spell_legal[rows[reset_spell], bowlers[reset_spell]] = 0
            self.bowler_last_over[rows, bowlers] = overs
            self.bowler_idx[rows] = bowlers

    def apply_events(
        self, active_idx: np.ndarray, classes: np.ndarray, events: dict[str, np.ndarray]
    ) -> None:
        """Apply sampled (or forced historical) events to active rows."""
        rows = active_idx
        striker = self.striker_pos[rows].astype(np.int64)
        non_striker = self.non_striker_pos[rows].astype(np.int64)
        bowler = self.bowler_idx[rows].astype(np.int64)
        over_before = (self.legal_balls[rows] // 6).astype(np.int64)

        self.score[rows] += events["runs_total"]
        self.wickets[rows] += events["wicket"]
        self.legal_balls[rows] += events["legal"]
        self.attempts[rows] += 1

        ball_faced = events["wide"] == 0
        batter_dot = (
            ball_faced & (events["runs_batter"] == 0) & (events["striker_dismissed"] == 0)
        ).astype(np.int16)
        boundary = ((events["runs_batter"] == 4) | (events["runs_batter"] == 6)).astype(np.int16)
        faced_rows = rows[ball_faced]
        faced_striker = striker[ball_faced]
        balls_before = self.batter_fig[faced_rows, faced_striker, 0].copy()
        self._append_recent(
            self.batter_recent_buffer,
            self.batter_prev6,
            self.batter_prev12,
            faced_rows,
            faced_striker,
            balls_before,
            np.column_stack(
                [events["runs_batter"][ball_faced], boundary[ball_faced], batter_dot[ball_faced]]
            ),
        )
        self.batter_fig[faced_rows, faced_striker, 0] += 1
        self.batter_fig[faced_rows, faced_striker, 1] += events["runs_batter"][ball_faced]
        self.batter_fig[faced_rows, faced_striker, 2] += events["runs_batter"][ball_faced] == 4
        self.batter_fig[faced_rows, faced_striker, 3] += events["runs_batter"][ball_faced] == 6
        self.batter_fig[faced_rows, faced_striker, 4] += batter_dot[ball_faced]

        bowler_dot = ((events["legal"] == 1) & (events["runs_total"] == 0)).astype(np.int16)
        attempts_before = self.bowler_fig[rows, bowler, 0].copy()
        self._append_recent(
            self.bowler_recent_buffer,
            self.bowler_prev6,
            self.bowler_prev12,
            rows,
            bowler,
            attempts_before,
            np.column_stack([events["conceded"], events["bowler_wicket"], bowler_dot]),
        )
        self.bowler_fig[rows, bowler, 0] += 1
        self.bowler_fig[rows, bowler, 1] += events["legal"]
        self.bowler_fig[rows, bowler, 2] += events["conceded"]
        self.bowler_fig[rows, bowler, 3] += events["bowler_wicket"]
        self.bowler_fig[rows, bowler, 4] += bowler_dot
        self.bowler_fig[rows, bowler, 5] += events["runs_batter"] == 4
        self.bowler_fig[rows, bowler, 6] += events["runs_batter"] == 6
        self.bowler_fig[rows, bowler, 7] += events["wide"]
        self.bowler_fig[rows, bowler, 8] += events["no_ball"]
        self.bowler_spell_legal[rows, bowler] += events["legal"]

        wicket = events["wicket"] == 1
        self.partnership_runs[rows] = np.where(
            wicket, 0, self.partnership_runs[rows] + events["runs_total"]
        )
        self.partnership_balls[rows] = np.where(
            wicket, 0, self.partnership_balls[rows] + ball_faced.astype(np.int16)
        )

        # Sequence history records the delivery just bowled.
        self.seq_outcome[rows, :-1] = self.seq_outcome[rows, 1:]
        self.seq_outcome[rows, -1] = classes
        numeric = np.zeros((len(rows), 6), dtype=np.float32)
        numeric[:, 0] = np.clip(events["runs_total"], 0, 9) / 6.0
        numeric[:, 1] = events["wicket"]
        numeric[:, 2] = events["legal"]
        formats = [self.contexts[i].match_format or "T20" for i in self.context_idx[rows]]
        row_phases = [
            sequence_phase(phase_for_over(int(over), fmt))
            for over, fmt in zip(over_before, formats, strict=True)
        ]
        for phase_index, phase in enumerate(PHASES):
            numeric[:, 3 + phase_index] = [p == phase for p in row_phases]
        self.seq_numeric[rows, :-1] = self.seq_numeric[rows, 1:]
        self.seq_numeric[rows, -1] = numeric
        self.seq_striker_pos[rows, :-1] = self.seq_striker_pos[rows, 1:]
        self.seq_striker_pos[rows, -1] = striker
        self.seq_bowler_idx[rows, :-1] = self.seq_bowler_idx[rows, 1:]
        self.seq_bowler_idx[rows, -1] = bowler
        self.seq_len[rows] = np.minimum(self.seq_len[rows] + 1, SEQUENCE_LENGTH)

        # Ends after crossing, then dismissal replacement, then over swap.
        crossed = events["crossed"] == 1
        striker_end = np.where(crossed, non_striker, striker)
        non_striker_end = np.where(crossed, striker, non_striker)
        dismissed_pos = np.where(
            events["striker_dismissed"] == 1,
            striker,
            np.where(events["non_striker_dismissed"] == 1, non_striker, -1),
        )
        has_dismissal = dismissed_pos >= 0
        if has_dismissal.any():
            self.batter_dismissed[rows[has_dismissal], dismissed_pos[has_dismissal]] = True
        replacement = self.next_batter_pos[rows].astype(np.int64)
        order_lengths = np.array([len(c.batting_order) for c in self.contexts])[
            self.context_idx[rows]
        ]
        can_replace = has_dismissal & (self.wickets[rows] < 10) & (replacement < order_lengths)
        dismissed_at_striker_end = can_replace & (dismissed_pos == striker_end)
        dismissed_at_non_striker_end = can_replace & (dismissed_pos == non_striker_end)
        striker_end = np.where(dismissed_at_striker_end, replacement, striker_end)
        non_striker_end = np.where(dismissed_at_non_striker_end, replacement, non_striker_end)
        self.next_batter_pos[rows] += can_replace.astype(np.int16)

        over_complete = (events["legal"] == 1) & (self.legal_balls[rows] % 6 == 0)
        total_balls = np.array([c.total_legal_balls for c in self.contexts])[self.context_idx[rows]]
        targets = np.array(
            [c.target_runs if c.target_runs is not None else -1 for c in self.contexts],
            dtype=np.float64,
        )[self.context_idx[rows]]
        if self.target_override is not None:
            override = self.target_override[rows]
            targets = np.where(np.isnan(override), targets, override)
        finished = (
            (self.wickets[rows] >= 10)
            | (self.legal_balls[rows] >= total_balls)
            | ((targets >= 0) & (self.score[rows] >= targets))
        )
        swap = over_complete & ~finished
        self.striker_pos[rows] = np.where(swap, non_striker_end, striker_end)
        self.non_striker_pos[rows] = np.where(swap, striker_end, non_striker_end)
        self.active[rows] = ~finished

    @staticmethod
    def _append_recent(
        buffer: np.ndarray,
        prev6: np.ndarray,
        prev12: np.ndarray,
        rows: np.ndarray,
        players: np.ndarray,
        counts_before: np.ndarray,
        entries: np.ndarray,
    ) -> None:
        """Append recent-ball entries, maintaining prev-6/prev-12 sums."""
        if len(rows) == 0:
            return
        entries = entries.astype(np.int32)
        for window, sums in ((6, prev6), (12, prev12)):
            expired = counts_before >= window
            if expired.any():
                old = buffer[
                    rows[expired],
                    players[expired],
                    (counts_before[expired] - window) % SEQUENCE_LENGTH,
                ].astype(np.int32)
                sums[rows[expired], players[expired]] -= old
            sums[rows, players] += entries
        buffer[rows, players, counts_before % SEQUENCE_LENGTH] = entries.astype(np.int16)


class Predictor(Protocol):
    """Batch next-ball predictor: probabilities for the active rows."""

    def predict(self, state: SimulationState, active_idx: np.ndarray) -> np.ndarray:
        """Return an ``(len(active_idx), 10)`` probability array."""
        ...


# ---------------------------------------------------------------------------
# Simulation driver and results
# ---------------------------------------------------------------------------


@dataclass
class SimulationResult:
    """Raw per-simulation outcomes plus the contexts they belong to."""

    contexts: list[InningsContext]
    context_idx: np.ndarray
    initial_score: np.ndarray
    initial_wickets: np.ndarray
    final_score: np.ndarray
    final_wickets: np.ndarray
    legal_balls: np.ndarray
    attempts: np.ndarray
    batter_additional_runs: np.ndarray
    batter_final_runs: np.ndarray
    batter_dismissed: np.ndarray
    bowler_additional_wickets: np.ndarray
    bowler_additional_conceded: np.ndarray
    stop_reason: np.ndarray  # "innings_end" or "over_end" per simulation

    def rows_for_context(self, context_index: int) -> np.ndarray:
        return np.flatnonzero(self.context_idx == context_index)

    def chase_outcomes(self, context_index: int) -> dict[str, float]:
        """Win/tie/loss probabilities for a chase context."""
        context = self.contexts[context_index]
        if context.target_runs is None:
            raise ValueError("chase_outcomes requires a target")
        rows = self.rows_for_context(context_index)
        scores = self.final_score[rows]
        return {
            "win": float(np.mean(scores >= context.target_runs)),
            "tie": float(np.mean(scores == context.target_runs - 1)),
            "loss": float(np.mean(scores < context.target_runs - 1)),
        }


def summarise_distribution(values: np.ndarray) -> dict[str, float]:
    """Mean/median/quantiles for a simulated distribution."""
    values = np.asarray(values, dtype=np.float64)
    quantiles = np.quantile(values, [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
    return {
        "mean": float(values.mean()),
        "sd": float(values.std()),
        "p05": float(quantiles[0]),
        "p10": float(quantiles[1]),
        "p25": float(quantiles[2]),
        "median": float(quantiles[3]),
        "p75": float(quantiles[4]),
        "p90": float(quantiles[5]),
        "p95": float(quantiles[6]),
    }


def innings_summary(result: SimulationResult, context_index: int) -> dict[str, Any]:
    """Headline distributions for one context in a result."""
    rows = result.rows_for_context(context_index)
    context = result.contexts[context_index]
    summary: dict[str, Any] = {
        "n_sims": len(rows),
        "final_score": summarise_distribution(result.final_score[rows]),
        "additional_runs": summarise_distribution(
            result.final_score[rows] - result.initial_score[rows]
        ),
        "final_wickets": summarise_distribution(result.final_wickets[rows]),
        "legal_balls": summarise_distribution(result.legal_balls[rows]),
    }
    if context.target_runs is not None:
        summary["chase"] = result.chase_outcomes(context_index)
    return summary


def batter_summary(
    result: SimulationResult, context_index: int, batting_position: int
) -> dict[str, Any]:
    """Additional-runs distribution for a batting-order position (1-based)."""
    rows = result.rows_for_context(context_index)
    position = batting_position - 1
    additional = result.batter_additional_runs[rows, position]
    final = result.batter_final_runs[rows, position]
    return {
        "player_id": result.contexts[context_index].batting_order[position],
        "additional_runs": summarise_distribution(additional),
        "dismissal_probability": float(result.batter_dismissed[rows, position].mean()),
        "prob_50": float(np.mean(final >= 50)),
        "prob_100": float(np.mean(final >= 100)),
    }


def bowler_summary(result: SimulationResult, context_index: int, bowler_id: str) -> dict[str, Any]:
    """Additional wickets/runs distributions for a bowler in the pool."""
    rows = result.rows_for_context(context_index)
    index = result.contexts[context_index].bowling_pool.index(bowler_id)
    wickets = result.bowler_additional_wickets[rows, index]
    return {
        "player_id": bowler_id,
        "additional_wickets": summarise_distribution(wickets),
        "prob_at_least_1_wicket": float(np.mean(wickets >= 1)),
        "prob_at_least_3_wickets": float(np.mean(wickets >= 3)),
        "additional_runs_conceded": summarise_distribution(
            result.bowler_additional_conceded[rows, index]
        ),
    }


def simulate(
    contexts: list[InningsContext],
    predictor: Predictor,
    event_table: EventTable,
    n_sims: int = 10_000,
    seed: int = 42,
    initial_states: list[InitialState] | None = None,
    sims_per_context: list[int] | None = None,
    stop_after_over: bool = False,
    max_attempts: int = 2_000,
) -> SimulationResult:
    """Simulate innings (or the next over) for one or more contexts.

    With ``stop_after_over`` each simulation stops at the end of the over
    in progress at entry (or the innings end, whichever comes first), so
    final-minus-initial score/wickets are the next-over distributions.
    Deterministic for a fixed ``seed``.
    """
    counts = sims_per_context or [n_sims] * len(contexts)
    state = SimulationState(contexts, counts, initial_states)
    prepare = getattr(predictor, "prepare", None)
    if callable(prepare):
        prepare(contexts)
    rng = np.random.default_rng(seed)
    stop_legal = None
    if stop_after_over:
        stop_legal = ((state.legal_balls // 6) + 1) * 6
    stop_reason = np.full(state.n, "innings_end", dtype=object)
    output_reported = False
    for _ in range(max_attempts):
        active_idx = np.flatnonzero(state.active)
        if len(active_idx) == 0:
            break
        state.ensure_bowler(active_idx)
        probabilities = np.asarray(predictor.predict(state, active_idx), dtype=np.float64)
        if probabilities.shape != (len(active_idx), len(OUTCOME_CLASSES)):
            report_invalid_output(f"wrong shape {probabilities.shape}")
            raise ValueError(f"Predictor returned shape {probabilities.shape}")
        totals = probabilities.sum(axis=1, keepdims=True)
        if not output_reported and not np.isfinite(totals).all():
            # NaN passes the check below and would be sampled as dot balls.
            output_reported = True
            report_invalid_output("non-finite probabilities")
        if np.any(totals <= 0) or np.any(probabilities < 0):
            report_invalid_output("negative or all-zero probabilities")
            raise ValueError("Predictor returned invalid probabilities")
        probabilities = probabilities / totals
        draws = rng.random(len(active_idx))
        classes = (np.cumsum(probabilities, axis=1) < draws[:, None]).sum(axis=1)
        classes = np.clip(classes, 0, len(OUTCOME_CLASSES) - 1)
        events = event_table.sample(classes, rng)
        state.apply_events(active_idx, classes, events)
        if stop_legal is not None:
            reached = state.active & (state.legal_balls >= stop_legal)
            stop_reason[reached] = "over_end"
            state.active[reached] = False
    else:
        raise RuntimeError(f"Simulations did not finish within {max_attempts} attempts")
    return SimulationResult(
        contexts=contexts,
        context_idx=state.context_idx,
        initial_score=state.initial_score,
        initial_wickets=state.initial_wickets,
        final_score=state.score.copy(),
        final_wickets=state.wickets.copy(),
        legal_balls=state.legal_balls.copy(),
        attempts=state.attempts.copy(),
        batter_additional_runs=state.batter_fig[:, :, 1] - state.initial_batter_runs,
        batter_final_runs=state.batter_fig[:, :, 1].copy(),
        batter_dismissed=state.batter_dismissed.copy(),
        bowler_additional_wickets=state.bowler_fig[:, :, 3] - state.initial_bowler_wickets,
        bowler_additional_conceded=state.bowler_fig[:, :, 2] - state.initial_bowler_conceded,
        stop_reason=stop_reason,
    )
