"""Multi-innings Test/first-class match simulator (Milestone 13).

Ball-by-ball Monte Carlo over a whole multi-day match, from any state
(match start, innings break, mid-innings) to win/draw/loss (tie handled:
aggregate scores level when the fourth innings ends all out).

Design notes, all documented in reports/milestone-13-mens-test.md:

- Next-ball probabilities come from the same predictor protocol as the
  limited-overs simulator (neural ensemble + feature assembler); the
  assembler reads per-row multi-day context from ``state.test_rows``
  (TEST_EXTRA_COLUMNS), maintained here vectorised per ball.
- Detailed events are sampled from the format's empirical EventTable,
  exactly as Milestone 5.
- Time budget: each simulation samples total available legal balls as
  scheduled budget minus lost balls, where the lost-balls distribution
  is fitted on pre-2025 matches that reached the final scheduled day
  (rain/bad-light/over-rate loss; see ``fit_time_budget``). Entering
  mid-match conditions on balls already bowled. This is the honest
  treatment of "overs remaining unknown": a distribution, not a point.
- Declaration policy: heuristic thresholds on lead and balls remaining
  (innings 1 and 3), calibrated so simulated declaration leads/time
  roughly match pre-2025 declared innings; ``declaration_aggression``
  scales thresholds for sensitivity analysis.
- Follow-on: enforced with an empirical probability fitted pre-2025
  (by deficit bucket), sampled per simulation.
- Bowling allocation: no overs cap; per-over choice by pool priority
  (caller order = quality), spell length and rest heuristics, new-ball
  bonus for the two highest-priority bowlers. No consecutive overs.
- Batting order fixed per team; retired hurt not modelled (event table
  excludes it, as Milestone 5).

The state object duck-types the fields FeatureAssembler and the neural
predictor read from SimulationState, so no limited-overs code paths
change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from cricket_predictor.competitions import (
    LEGAL_BALLS_PER_DAY,
    NEW_BALL_OVERS,
    scheduled_days_of,
)
from cricket_predictor.evaluation.metrics import OUTCOME_CLASSES
from cricket_predictor.features.build import TEST_EXTRA_COLUMNS, follow_on_threshold
from cricket_predictor.simulator.engine import (
    SEQUENCE_LENGTH,
    EventTable,
    InningsContext,
    phase_for_over,
    report_invalid_output,
    sequence_phase,
)

# Outcome codes per simulation.
UNDECIDED, TEAM0_WIN, TEAM1_WIN, DRAW, TIE = 0, 1, 2, 3, 4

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


@dataclass
class TestMatchSetup:
    """Everything fixed about a multi-day match being simulated."""

    competition: str
    team_names: tuple[str, str]
    batting_orders: tuple[tuple[str, ...], tuple[str, ...]]
    bowling_pools: tuple[tuple[str, ...], tuple[str, ...]]
    venue_id: str | None = None
    season_start_year: int = 2025
    rules_version: str = "test-standard"
    toss_decision: str | None = None
    toss_winner_team: int | None = None  # index into team_names
    scheduled_days: int | None = None
    # Snapshot bundles per batting-team index (prior-match features).
    snapshots: tuple[Any, Any] = (None, None)

    def __post_init__(self) -> None:
        if self.scheduled_days is None:
            self.scheduled_days = scheduled_days_of(self.competition) or 5
        for order in self.batting_orders:
            if len(order) < 2 or len(set(order)) != len(order):
                raise ValueError("batting orders must contain unique player IDs")
        for pool in self.bowling_pools:
            if len(pool) < 2 or len(set(pool)) != len(pool):
                raise ValueError("bowling pools must contain unique player IDs")

    @property
    def budget_balls(self) -> int:
        return int(self.scheduled_days or 5) * LEGAL_BALLS_PER_DAY


@dataclass
class TestEntryState:
    """Entry point: match start by default, or any live/replay state.

    ``innings_totals`` are completed innings in order, each
    ``{"team": 0|1, "runs": int, "wickets": int, "legal_balls": int}``.
    ``batting_team`` is the team batting in the current innings (index).
    Batter figures keyed by batting-order position; bowler figures by
    player ID (match figures for the bowling team).
    """

    innings_number: int = 1
    batting_team: int = 0
    innings_totals: tuple[dict[str, int], ...] = ()
    score: int = 0
    wickets: int = 0
    legal_balls: int = 0  # in current innings
    striker_pos: int = 0
    non_striker_pos: int = 1
    next_batter_pos: int = 2
    batter_figures: dict[int, dict[str, int]] = field(default_factory=dict)
    bowler_figures: dict[str, dict[str, int]] = field(default_factory=dict)
    partnership_runs: int = 0
    partnership_balls: int = 0
    current_bowler_id: str | None = None
    previous_bowler_id: str | None = None
    # Legal balls bowled in the match before the current innings;
    # derived from innings_totals when None.
    match_legal_balls_before_innings: int | None = None


@dataclass
class TimeBudget:
    """Empirical lost-balls distribution (legal balls) by scheduled days."""

    lost_balls_samples: dict[int, np.ndarray]
    scheduled_days: int = 5
    source: str = "pre-2025 matches reaching the final scheduled day"

    def sample_available(self, rng: np.random.Generator, n: int, budget: int) -> np.ndarray:
        samples = self.lost_balls_samples.get(self.scheduled_days)
        if samples is None or len(samples) == 0:
            return np.full(n, budget, dtype=np.int64)
        lost = samples[rng.integers(0, len(samples), size=n)]
        return np.maximum(budget - lost, 0).astype(np.int64)


def fit_time_budget(
    matches: pl.DataFrame,
    deliveries: pl.DataFrame,
    *,
    max_match_date_year: int = 2024,
) -> dict[int, TimeBudget]:
    """Fit lost-balls distributions per scheduled-days value, pre-2025.

    A match that reached its final scheduled day (total legal balls
    within one day of the scheduled budget) reveals its lost time:
    lost = budget - total legal balls, floored at 0 (over-rate gains
    and 96-over first-class days can exceed the 90-over budget; those
    count as 0 lost, documented). Matches ending early by result are
    censored and excluded, which biases lost time upward relative to
    all matches -- the conservative direction for draw probability.
    """
    totals = (
        deliveries.filter(pl.col("match_date").dt.year() <= max_match_date_year)
        .group_by(["match_id", "competition_id"])
        .agg(pl.col("is_legal_delivery").sum().alias("legal_balls"))
    )
    out: dict[int, TimeBudget] = {}
    for days in (4, 5):
        budget = days * LEGAL_BALLS_PER_DAY
        rows = totals.filter(
            pl.col("competition_id").is_in(["test"] if days == 5 else ["fc"])
            & (pl.col("legal_balls") > budget - LEGAL_BALLS_PER_DAY)
        )
        lost = np.maximum(budget - rows["legal_balls"].to_numpy().astype(np.int64), 0)
        out[days] = TimeBudget(lost_balls_samples={days: lost}, scheduled_days=days)
    return out


def fit_follow_on_rate(
    matches: pl.DataFrame,
    deliveries: pl.DataFrame,
    *,
    max_match_date_year: int = 2024,
) -> dict[str, Any]:
    """Empirical follow-on enforcement rate pre-2025, by deficit bucket.

    Inferred from innings team order (same team batting innings 2 and
    3) where the innings-2 deficit met the threshold. Returns overall
    rate plus buckets; the simulator uses bucket rates with overall
    fallback.
    """
    innings = (
        deliveries.filter(pl.col("match_date").dt.year() <= max_match_date_year)
        .group_by(["match_id", "competition_id", "innings_index", "innings_team"])
        .agg(
            (pl.col("score_before") + pl.col("runs_total")).max().alias("runs"),
        )
        .sort(["match_id", "innings_index"])
    )
    by_match: dict[str, list[dict[str, Any]]] = {}
    for row in innings.iter_rows(named=True):
        by_match.setdefault(row["match_id"], []).append(row)
    buckets: dict[str, list[int]] = {"150_249": [], "250_349": [], "350_plus": []}
    eligible = 0
    enforced = 0
    for rows in by_match.values():
        if len(rows) < 3:
            continue
        days = scheduled_days_of(rows[0]["competition_id"]) or 5
        threshold = follow_on_threshold(days)
        deficit = rows[0]["runs"] - rows[1]["runs"]
        if deficit < threshold:
            continue
        eligible += 1
        was_enforced = rows[2]["innings_team"] == rows[1]["innings_team"]
        enforced += int(was_enforced)
        key = "150_249" if deficit < 250 else "250_349" if deficit < 350 else "350_plus"
        buckets[key].append(int(was_enforced))
    return {
        "eligible": eligible,
        "enforced": enforced,
        "overall_rate": (enforced / eligible) if eligible else 0.5,
        "buckets": {
            key: {
                "n": len(values),
                "rate": float(np.mean(values)) if values else None,
            }
            for key, values in buckets.items()
        },
    }


# Default follow-on enforcement probabilities if no fitted table is
# supplied (roughly the modern pre-2025 empirical pattern; the bundle
# builder embeds fitted values and the report shows them).
DEFAULT_FOLLOW_ON_RATES = {"150_249": 0.45, "250_349": 0.65, "350_plus": 0.80}


def _follow_on_probability(deficit: float, rates: dict[str, float]) -> float:
    if deficit < 250:
        return rates.get("150_249", 0.45)
    if deficit < 350:
        return rates.get("250_349", 0.65)
    return rates.get("350_plus", 0.80)


class TestSimulationState:
    """Vectorised multi-innings state; duck-types SimulationState fields."""

    def __init__(
        self,
        setup: TestMatchSetup,
        entry: TestEntryState,
        n_sims: int,
        *,
        available_balls: np.ndarray,
    ) -> None:
        self.setup = setup
        self.entry = entry
        self.n = n_sims
        # Contexts: batting_team x innings_number (index = team*4 + inn-1).
        self.contexts: list[InningsContext] = []
        for team in (0, 1):
            for innings_number in (1, 2, 3, 4):
                self.contexts.append(
                    InningsContext(
                        batting_team=setup.team_names[team],
                        bowling_team=setup.team_names[1 - team],
                        batting_order=setup.batting_orders[team],
                        bowling_pool=setup.bowling_pools[1 - team],
                        competition=setup.competition,
                        venue_id=setup.venue_id,
                        season_start_year=setup.season_start_year,
                        rules_version=setup.rules_version,
                        toss_decision=setup.toss_decision,
                        batting_team_won_toss=setup.toss_winner_team == team,
                        innings_number=innings_number,
                        target_runs=None,
                        total_legal_balls=setup.budget_balls,
                        max_bowler_overs=0,
                        match_format="TEST",
                        overs_per_innings=0,
                        scheduled_days=int(setup.scheduled_days or 5),
                        snapshot=setup.snapshots[team],
                    )
                )
        self.max_batters = max(len(o) for o in setup.batting_orders)
        self.max_bowlers = max(len(p) for p in setup.bowling_pools)
        n = n_sims
        self.innings_number = np.full(n, entry.innings_number, dtype=np.int16)
        self.batting_team = np.full(n, entry.batting_team, dtype=np.int16)
        self.context_idx = self.batting_team.astype(np.int32) * 4 + (
            self.innings_number.astype(np.int32) - 1
        )
        self.score = np.full(n, entry.score, dtype=np.int32)
        self.wickets = np.full(n, entry.wickets, dtype=np.int16)
        self.legal_balls = np.full(n, entry.legal_balls, dtype=np.int32)
        self.striker_pos = np.full(n, entry.striker_pos, dtype=np.int16)
        self.non_striker_pos = np.full(n, entry.non_striker_pos, dtype=np.int16)
        self.next_batter_pos = np.full(n, entry.next_batter_pos, dtype=np.int16)
        self.partnership_runs = np.full(n, entry.partnership_runs, dtype=np.int32)
        self.partnership_balls = np.full(n, entry.partnership_balls, dtype=np.int16)
        self.batter_fig = np.zeros((n, self.max_batters, len(_BATTER_FIG_FIELDS)), dtype=np.int32)
        self.batter_dismissed = np.zeros((n, self.max_batters), dtype=bool)
        self.batter_recent_buffer = np.zeros(
            (n, self.max_batters, SEQUENCE_LENGTH, 3), dtype=np.int16
        )
        self.batter_prev6 = np.zeros((n, self.max_batters, 3), dtype=np.int32)
        self.batter_prev12 = np.zeros((n, self.max_batters, 3), dtype=np.int32)
        for position, figures in entry.batter_figures.items():
            for j, name in enumerate(_BATTER_FIG_FIELDS):
                self.batter_fig[:, position, j] = figures.get(name, 0)
        # Bowler figures are match figures per bowling team; the
        # assembler reads the current bowling team's view.
        self.bowler_fig_by_team = np.zeros(
            (n, 2, self.max_bowlers, len(_BOWLER_FIG_FIELDS)), dtype=np.int32
        )
        self.bowler_recent_by_team = np.zeros(
            (n, 2, self.max_bowlers, SEQUENCE_LENGTH, 3), dtype=np.int16
        )
        self.bowler_prev6_by_team = np.zeros((n, 2, self.max_bowlers, 3), dtype=np.int32)
        self.bowler_prev12_by_team = np.zeros((n, 2, self.max_bowlers, 3), dtype=np.int32)
        bowling_team = 1 - entry.batting_team
        pool = setup.bowling_pools[bowling_team]
        for bowler_id, figures in entry.bowler_figures.items():
            if bowler_id not in pool:
                continue
            idx = pool.index(bowler_id)
            for j, name in enumerate(_BOWLER_FIG_FIELDS):
                self.bowler_fig_by_team[:, bowling_team, idx, j] = figures.get(name, 0)
        self.bowler_spell_legal = np.zeros((n, self.max_bowlers), dtype=np.int16)
        self.bowler_overs_since = np.full((n, self.max_bowlers), -1, dtype=np.int16)
        self.bowler_last_over = np.full((n, self.max_bowlers), -1, dtype=np.int16)
        self.bowler_idx = np.full(n, -1, dtype=np.int16)
        self.previous_bowler_idx = np.full(n, -1, dtype=np.int16)
        if entry.current_bowler_id and entry.current_bowler_id in pool:
            self.bowler_idx[:] = pool.index(entry.current_bowler_id)
            self.bowler_last_over[:, pool.index(entry.current_bowler_id)] = entry.legal_balls // 6
        if entry.previous_bowler_id and entry.previous_bowler_id in pool:
            self.previous_bowler_idx[:] = pool.index(entry.previous_bowler_id)
        self.attempts = np.zeros(n, dtype=np.int32)
        self.active = np.ones(n, dtype=bool)
        self.seq_outcome = np.full((n, SEQUENCE_LENGTH), len(OUTCOME_CLASSES), dtype=np.int64)
        self.seq_numeric = np.zeros((n, SEQUENCE_LENGTH, 6), dtype=np.float32)
        self.seq_striker_pos = np.full((n, SEQUENCE_LENGTH), -1, dtype=np.int16)
        self.seq_bowler_idx = np.full((n, SEQUENCE_LENGTH), -1, dtype=np.int16)
        self.seq_len = np.zeros(n, dtype=np.int16)
        self.target_override: np.ndarray | None = None
        # Completed innings totals per row: [n, 4] runs/wickets/legal/team.
        self.totals_runs = np.zeros((n, 4), dtype=np.int32)
        self.totals_wickets = np.zeros((n, 4), dtype=np.int16)
        self.totals_legal = np.zeros((n, 4), dtype=np.int32)
        self.totals_team = np.full((n, 4), -1, dtype=np.int16)
        for i, total in enumerate(entry.innings_totals):
            self.totals_runs[:, i] = total["runs"]
            self.totals_wickets[:, i] = total["wickets"]
            self.totals_legal[:, i] = total["legal_balls"]
            self.totals_team[:, i] = total["team"]
        before = entry.match_legal_balls_before_innings
        if before is None:
            before = int(sum(t["legal_balls"] for t in entry.innings_totals))
        self.match_legal_balls = np.full(n, before + entry.legal_balls, dtype=np.int64)
        self.available_balls = available_balls.astype(np.int64)
        self.outcome = np.zeros(n, dtype=np.int16)
        self.declared = np.zeros((n, 4), dtype=bool)
        self.follow_on_enforced = np.zeros(n, dtype=bool)
        self.test_rows: dict[str, np.ndarray] = {
            column: np.zeros(n, dtype=np.float64) for column in TEST_EXTRA_COLUMNS
        }
        self._refresh_test_rows(np.arange(n))

    # -- assembler-facing views -------------------------------------------
    @property
    def bowler_fig(self) -> np.ndarray:
        bowling = 1 - self.batting_team
        return self.bowler_fig_by_team[np.arange(self.n), bowling]

    @property
    def batter_recent_buffer_view(self) -> np.ndarray:  # pragma: no cover - parity only
        return self.batter_recent_buffer

    @property
    def bowler_recent_buffer(self) -> np.ndarray:
        bowling = 1 - self.batting_team
        return self.bowler_recent_by_team[np.arange(self.n), bowling]

    @property
    def bowler_prev6(self) -> np.ndarray:
        bowling = 1 - self.batting_team
        return self.bowler_prev6_by_team[np.arange(self.n), bowling]

    @property
    def bowler_prev12(self) -> np.ndarray:
        bowling = 1 - self.batting_team
        return self.bowler_prev12_by_team[np.arange(self.n), bowling]

    def _team_totals(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(batting team completed runs, other team completed runs)."""
        batting = self.batting_team[rows]
        completed = self.totals_team[rows] >= 0
        batting_runs = np.where(
            completed & (self.totals_team[rows] == batting[:, None]),
            self.totals_runs[rows],
            0,
        ).sum(axis=1)
        other_runs = np.where(
            completed & (self.totals_team[rows] != batting[:, None]),
            self.totals_runs[rows],
            0,
        ).sum(axis=1)
        return batting_runs.astype(np.float64), other_runs.astype(np.float64)

    def _refresh_test_rows(self, rows: np.ndarray) -> None:
        if len(rows) == 0:
            return
        setup = self.setup
        days = int(setup.scheduled_days or 5)
        budget = setup.budget_balls
        match_legal = self.match_legal_balls[rows].astype(np.float64)
        balls_remaining = np.maximum(budget - match_legal, 0)
        batting_prev, other_total = self._team_totals(rows)
        score = self.score[rows].astype(np.float64)
        wickets = self.wickets[rows].astype(np.float64)
        innings = self.innings_number[rows].astype(np.float64)
        legal = self.legal_balls[rows].astype(np.float64)
        prev_runs = np.full(len(rows), np.nan)
        has_prev = innings >= 2
        if has_prev.any():
            prev_idx = (innings[has_prev] - 2).astype(int)
            prev_runs[has_prev] = self.totals_runs[rows[has_prev], prev_idx]
        threshold = follow_on_threshold(days)
        follow_margin = np.where(
            innings == 2,
            (self.totals_runs[rows, 0] - threshold + 1) - score,
            np.nan,
        )
        target_4th = np.where(innings >= 4, other_total - batting_prev + 1, np.nan)
        runs_required = np.where(innings >= 4, np.maximum(target_4th - score, 0), np.nan)
        required_rate = np.where(
            (innings >= 4) & (balls_remaining > 0),
            runs_required / np.maximum(balls_remaining, 1) * 6,
            np.nan,
        )
        wickets_in_hand = np.maximum(10 - wickets, 0) + np.where(innings <= 2, 10, 0)
        cycle_overs = (legal // 6) % NEW_BALL_OVERS
        values = {
            "test_scheduled_days": np.full(len(rows), float(days)),
            "test_match_legal_balls_before": match_legal,
            "test_match_balls_remaining_est": balls_remaining,
            "test_day_proxy": np.minimum(match_legal // LEGAL_BALLS_PER_DAY + 1, days),
            "test_session_proxy": (match_legal % LEGAL_BALLS_PER_DAY) // (LEGAL_BALLS_PER_DAY // 3),
            "test_ball_age_overs": (legal % (NEW_BALL_OVERS * 6)) / 6,
            "test_overs_until_new_ball": (NEW_BALL_OVERS - cycle_overs) % NEW_BALL_OVERS,
            "test_innings_lead": batting_prev + score - other_total,
            "test_prev_innings_runs": prev_runs,
            "test_follow_on_enforced": self.follow_on_enforced[rows].astype(np.float64),
            "test_follow_on_margin": follow_margin,
            "test_target_runs_4th": target_4th,
            "test_runs_required_4th": runs_required,
            "test_required_rate_4th": required_rate,
            "test_wickets_in_hand_match": wickets_in_hand,
            "test_draw_pressure": np.minimum(
                balls_remaining / np.maximum(wickets_in_hand * 54, 1), 3.0
            ),
        }
        for column, column_values in values.items():
            self.test_rows[column][rows] = column_values


@dataclass
class TestMatchResult:
    setup: TestMatchSetup
    entry: TestEntryState
    outcome: np.ndarray  # TEAM0_WIN/TEAM1_WIN/DRAW/TIE per sim
    innings_runs: np.ndarray  # [n, 4], -1 if innings never started
    innings_wickets: np.ndarray
    innings_legal_balls: np.ndarray
    innings_team: np.ndarray
    declared: np.ndarray
    follow_on_enforced: np.ndarray
    match_legal_balls: np.ndarray
    available_balls: np.ndarray

    def probabilities(self) -> dict[str, float]:
        n = len(self.outcome)
        return {
            "team_0_win": float(np.mean(self.outcome == TEAM0_WIN)),
            "draw": float(np.mean(self.outcome == DRAW)),
            "team_1_win": float(np.mean(self.outcome == TEAM1_WIN)),
            "tie": float(np.mean(self.outcome == TIE)),
            "n_sims": n,
        }


def _choose_bowlers(state: TestSimulationState, rows: np.ndarray) -> None:
    """Pick the bowler for rows starting a new over (spell/rest heuristic)."""
    if len(rows) == 0:
        return
    setup = state.setup
    # Rows may span both bowling teams; handle per bowling team.
    for bowling_team in (0, 1):
        team_rows = rows[(1 - state.batting_team[rows]) == bowling_team]
        if len(team_rows) == 0:
            continue
        pool_size = len(setup.bowling_pools[bowling_team])
        overs_bowled = state.bowler_fig_by_team[team_rows, bowling_team, :, 1] / 6.0
        spell_overs = state.bowler_spell_legal[team_rows] / 6.0
        priority = np.arange(pool_size, dtype=np.float64)
        # Cost: priority rank dominates early; workload/spell fatigue and
        # a long-spell penalty rotate the attack. New-ball window bonus
        # for the two highest-priority bowlers.
        cost = (
            priority[None, :] * 1.0
            + overs_bowled[:, :pool_size] * 0.08
            + np.maximum(spell_overs[:, :pool_size] - 5, 0) * 1.5
        )
        cycle_over = (state.legal_balls[team_rows] // 6) % NEW_BALL_OVERS
        new_ball = cycle_over < 10
        if new_ball.any():
            cost[new_ball, :2] -= 2.0
        previous = state.previous_bowler_idx[team_rows]
        valid_previous = (previous >= 0) & (previous < pool_size)
        if valid_previous.any():
            cost[np.arange(len(team_rows))[valid_previous], previous[valid_previous]] = 1e9
        chosen = np.argmin(cost, axis=1)
        # Spell bookkeeping mirrors the limited-overs engine: a gap of
        # more than the single rest over starts a new spell.
        over = (state.legal_balls[team_rows] // 6).astype(np.int64)
        last_over = state.bowler_last_over[team_rows, chosen]
        gap = over - last_over
        reset = (last_over < 0) | (gap > 2)
        state.bowler_spell_legal[team_rows[reset], chosen[reset]] = 0
        overs_since = np.where(last_over < 0, -1, gap - 1)
        state.bowler_overs_since[team_rows, chosen] = overs_since.astype(np.int16)
        state.bowler_last_over[team_rows, chosen] = over.astype(np.int16)
        state.bowler_idx[team_rows] = chosen.astype(np.int16)


def _declaration_rows(
    state: TestSimulationState,
    rows: np.ndarray,
    *,
    aggression: float = 1.0,
) -> np.ndarray:
    """Rows whose captain declares at this over boundary (heuristic).

    Innings 1: declare only with a very large total and limited time
    left. Innings 3 (leading): declare when the lead makes the chase
    required rate (over estimated balls remaining) exceed a threshold,
    or late with a solid lead, or with the tail exposed and a big lead.
    ``aggression`` > 1 declares earlier (thresholds scaled down).
    """
    if len(rows) == 0:
        return rows
    innings = state.innings_number[rows]
    score = state.score[rows].astype(np.float64)
    wickets = state.wickets[rows]
    batting_prev, other_total = state._team_totals(rows)  # noqa: SLF001
    lead = batting_prev + score - other_total
    balls_remaining = np.maximum(
        state.available_balls[rows] - state.match_legal_balls[rows], 0
    ).astype(np.float64)
    overs_remaining = balls_remaining / 6.0
    declare = np.zeros(len(rows), dtype=bool)
    # Innings 1: empirical pre-2025 Test declarations median 542 runs
    # (7 wkts) with ~1,800 scheduled balls left (overstates true time
    # left; lost time is already in available_balls here).
    declare |= (
        (innings == 1)
        & (score >= 540 / aggression)
        & (overs_remaining <= 0.68 * state.setup.budget_balls / 6)
    )
    # Innings 2 (batting second with a big lead): empirical median
    # declaration 523 runs; declare to leave time to bowl the
    # opposition out twice / set up a chase.
    declare |= (innings == 2) & (lead >= 260 / aggression) & (overs_remaining <= 130)
    # Innings 3 leading: required-rate threshold falls as time runs out
    # because wickets, not runs, become the binding constraint.
    chase_rate = np.where(overs_remaining > 0, (lead + 1) / np.maximum(overs_remaining, 1), np.inf)
    declare |= (
        (innings == 3)
        & (lead >= 220 / aggression)
        & (chase_rate >= 4.2 / aggression)
        & (overs_remaining <= 150)
    )
    declare |= (innings == 3) & (lead >= 320 / aggression) & (overs_remaining <= 110)
    declare |= (innings == 3) & (lead >= 180 / aggression) & (overs_remaining <= 60)
    declare |= (innings == 3) & (lead >= 380 / aggression) & (wickets >= 7)
    # Never declare with fewer than 2 wickets down in innings 3 unless
    # the lead is enormous (captains bat on for milestones/time).
    declare &= ~((innings == 3) & (wickets < 2) & (lead < 500))
    return rows[declare]


def _finish_innings(
    state: TestSimulationState,
    rows: np.ndarray,
    rng: np.random.Generator,
    follow_on_rates: dict[str, float],
) -> None:
    """Record completed innings for rows and transition or end the match."""
    if len(rows) == 0:
        return
    innings_idx = (state.innings_number[rows] - 1).astype(int)
    state.totals_runs[rows, innings_idx] = state.score[rows]
    state.totals_wickets[rows, innings_idx] = state.wickets[rows]
    state.totals_legal[rows, innings_idx] = state.legal_balls[rows]
    state.totals_team[rows, innings_idx] = state.batting_team[rows]

    for row in rows:
        innings = int(state.innings_number[row])
        batting = int(state.batting_team[row])
        totals = state.totals_runs[row]
        teams = state.totals_team[row]
        aggregate = [
            int(totals[(teams == team)].sum()) if (teams == team).any() else 0 for team in (0, 1)
        ]
        if innings == 4:
            target = aggregate[1 - batting] - (aggregate[batting] - int(state.score[row])) + 1
            if state.score[row] >= target:
                state.outcome[row] = TEAM0_WIN if batting == 0 else TEAM1_WIN
            elif aggregate[batting] == aggregate[1 - batting]:
                state.outcome[row] = TIE
            else:
                state.outcome[row] = TEAM0_WIN if batting == 1 else TEAM1_WIN
            state.active[row] = False
            continue
        if innings == 3:
            # Innings victory: side batting twice still behind.
            twice_team = int(teams[1]) if teams[1] == teams[2] else int(teams[0])
            # The team that has batted twice is determined by totals_team.
            counts = [int((teams[:3] == team).sum()) for team in (0, 1)]
            twice_team = 0 if counts[0] == 2 else 1
            if aggregate[twice_team] < aggregate[1 - twice_team]:
                winner = 1 - twice_team
                state.outcome[row] = TEAM0_WIN if winner == 0 else TEAM1_WIN
                state.active[row] = False
                continue
            if aggregate[twice_team] == aggregate[1 - twice_team]:
                # Level aggregates: fourth innings target is 1.
                pass
            next_batting = 1 - batting
        elif innings == 2:
            deficit = int(totals[0]) - int(totals[1])
            threshold = follow_on_threshold(int(state.setup.scheduled_days or 5))
            if deficit >= threshold and rng.random() < _follow_on_probability(
                deficit, follow_on_rates
            ):
                next_batting = batting  # follow-on: same team bats again
                state.follow_on_enforced[row] = True
            else:
                next_batting = 1 - batting
        else:  # innings 1
            next_batting = 1 - batting
        # Transition to next innings.
        state.innings_number[row] = innings + 1
        state.batting_team[row] = next_batting
        state.context_idx[row] = next_batting * 4 + innings
        state.score[row] = 0
        state.wickets[row] = 0
        state.legal_balls[row] = 0
        state.striker_pos[row] = 0
        state.non_striker_pos[row] = 1
        state.next_batter_pos[row] = 2
        state.partnership_runs[row] = 0
        state.partnership_balls[row] = 0
        state.batter_fig[row] = 0
        state.batter_dismissed[row] = False
        state.batter_recent_buffer[row] = 0
        state.batter_prev6[row] = 0
        state.batter_prev12[row] = 0
        state.bowler_spell_legal[row] = 0
        state.bowler_overs_since[row] = -1
        state.bowler_last_over[row] = -1
        state.bowler_idx[row] = -1
        state.previous_bowler_idx[row] = -1
        state.seq_outcome[row] = len(OUTCOME_CLASSES)
        state.seq_numeric[row] = 0
        state.seq_striker_pos[row] = -1
        state.seq_bowler_idx[row] = -1
        state.seq_len[row] = 0
    state._refresh_test_rows(rows)  # noqa: SLF001


def _apply_events(
    state: TestSimulationState,
    rows: np.ndarray,
    classes: np.ndarray,
    events: dict[str, np.ndarray],
) -> None:
    """Apply sampled events; mirrors engine.apply_events semantics."""
    striker = state.striker_pos[rows].astype(np.int64)
    non_striker = state.non_striker_pos[rows].astype(np.int64)
    bowler = state.bowler_idx[rows].astype(np.int64)
    bowling_team = (1 - state.batting_team[rows]).astype(np.int64)
    over_before = (state.legal_balls[rows] // 6).astype(np.int64)

    state.score[rows] += events["runs_total"]
    state.wickets[rows] += events["wicket"]
    state.legal_balls[rows] += events["legal"]
    state.match_legal_balls[rows] += events["legal"]
    state.attempts[rows] += 1

    ball_faced = events["wide"] == 0
    batter_dot = (
        ball_faced & (events["runs_batter"] == 0) & (events["striker_dismissed"] == 0)
    ).astype(np.int16)
    boundary = ((events["runs_batter"] == 4) | (events["runs_batter"] == 6)).astype(np.int16)
    faced_rows = rows[ball_faced]
    faced_striker = striker[ball_faced]
    balls_before = state.batter_fig[faced_rows, faced_striker, 0].copy()
    _append_recent(
        state.batter_recent_buffer,
        state.batter_prev6,
        state.batter_prev12,
        faced_rows,
        faced_striker,
        balls_before,
        np.column_stack(
            [events["runs_batter"][ball_faced], boundary[ball_faced], batter_dot[ball_faced]]
        ),
    )
    state.batter_fig[faced_rows, faced_striker, 0] += 1
    state.batter_fig[faced_rows, faced_striker, 1] += events["runs_batter"][ball_faced]
    state.batter_fig[faced_rows, faced_striker, 2] += events["runs_batter"][ball_faced] == 4
    state.batter_fig[faced_rows, faced_striker, 3] += events["runs_batter"][ball_faced] == 6
    state.batter_fig[faced_rows, faced_striker, 4] += batter_dot[ball_faced]

    bowler_dot = ((events["legal"] == 1) & (events["runs_total"] == 0)).astype(np.int16)
    attempts_before = state.bowler_fig_by_team[rows, bowling_team, bowler, 0].copy()
    _append_recent_team(
        state,
        rows,
        bowling_team,
        bowler,
        attempts_before,
        np.column_stack([events["conceded"], events["bowler_wicket"], bowler_dot]),
    )
    fig = state.bowler_fig_by_team
    fig[rows, bowling_team, bowler, 0] += 1
    fig[rows, bowling_team, bowler, 1] += events["legal"]
    fig[rows, bowling_team, bowler, 2] += events["conceded"]
    fig[rows, bowling_team, bowler, 3] += events["bowler_wicket"]
    fig[rows, bowling_team, bowler, 4] += bowler_dot
    fig[rows, bowling_team, bowler, 5] += events["runs_batter"] == 4
    fig[rows, bowling_team, bowler, 6] += events["runs_batter"] == 6
    fig[rows, bowling_team, bowler, 7] += events["wide"]
    fig[rows, bowling_team, bowler, 8] += events["no_ball"]
    state.bowler_spell_legal[rows, bowler] += events["legal"]

    wicket = events["wicket"] == 1
    state.partnership_runs[rows] = np.where(
        wicket, 0, state.partnership_runs[rows] + events["runs_total"]
    )
    state.partnership_balls[rows] = np.where(
        wicket, 0, state.partnership_balls[rows] + ball_faced.astype(np.int16)
    )

    state.seq_outcome[rows, :-1] = state.seq_outcome[rows, 1:]
    state.seq_outcome[rows, -1] = classes
    numeric = np.zeros((len(rows), 6), dtype=np.float32)
    numeric[:, 0] = np.clip(events["runs_total"], 0, 9) / 6.0
    numeric[:, 1] = events["wicket"]
    numeric[:, 2] = events["legal"]
    phases = [sequence_phase(phase_for_over(int(o), "TEST")) for o in over_before]
    for phase_index, phase in enumerate(("powerplay", "middle", "death")):
        numeric[:, 3 + phase_index] = [p == phase for p in phases]
    state.seq_numeric[rows, :-1] = state.seq_numeric[rows, 1:]
    state.seq_numeric[rows, -1] = numeric
    state.seq_striker_pos[rows, :-1] = state.seq_striker_pos[rows, 1:]
    state.seq_striker_pos[rows, -1] = striker
    state.seq_bowler_idx[rows, :-1] = state.seq_bowler_idx[rows, 1:]
    state.seq_bowler_idx[rows, -1] = bowler
    state.seq_len[rows] = np.minimum(state.seq_len[rows] + 1, SEQUENCE_LENGTH)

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
        state.batter_dismissed[rows[has_dismissal], dismissed_pos[has_dismissal]] = True
    replacement = state.next_batter_pos[rows].astype(np.int64)
    order_lengths = np.array([len(state.setup.batting_orders[t]) for t in state.batting_team[rows]])
    can_replace = has_dismissal & (state.wickets[rows] < 10) & (replacement < order_lengths)
    dismissed_at_striker_end = can_replace & (dismissed_pos == striker_end)
    dismissed_at_non_striker_end = can_replace & (dismissed_pos == non_striker_end)
    striker_end = np.where(dismissed_at_striker_end, replacement, striker_end)
    non_striker_end = np.where(dismissed_at_non_striker_end, replacement, non_striker_end)
    state.next_batter_pos[rows] += can_replace.astype(np.int16)

    over_complete = (events["legal"] == 1) & (state.legal_balls[rows] % 6 == 0)
    if over_complete.any():
        completed = rows[over_complete]
        state.previous_bowler_idx[completed] = state.bowler_idx[completed]
    # Strike swap at over end (innings-end handling is external; the
    # swap is harmless if the innings ends, state resets on transition).
    swap = over_complete
    state.striker_pos[rows] = np.where(swap, non_striker_end, striker_end)
    state.non_striker_pos[rows] = np.where(swap, striker_end, non_striker_end)


def _append_recent(buffer, prev6, prev12, rows, players, counts_before, entries) -> None:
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


def _append_recent_team(state, rows, teams, players, counts_before, entries) -> None:
    if len(rows) == 0:
        return
    entries = entries.astype(np.int32)
    buffer = state.bowler_recent_by_team
    for window, sums in (
        (6, state.bowler_prev6_by_team),
        (12, state.bowler_prev12_by_team),
    ):
        expired = counts_before >= window
        if expired.any():
            old = buffer[
                rows[expired],
                teams[expired],
                players[expired],
                (counts_before[expired] - window) % SEQUENCE_LENGTH,
            ].astype(np.int32)
            sums[rows[expired], teams[expired], players[expired]] -= old
        sums[rows, teams, players] += entries
    buffer[rows, teams, players, counts_before % SEQUENCE_LENGTH] = entries.astype(np.int16)


def simulate_test_match(
    setup: TestMatchSetup,
    predictor: Any,
    event_table: EventTable,
    *,
    entry: TestEntryState | None = None,
    n_sims: int = 500,
    seed: int = 42,
    time_budget: TimeBudget | None = None,
    follow_on_rates: dict[str, float] | None = None,
    declaration_aggression: float = 1.0,
    max_attempts: int = 20000,
) -> TestMatchResult:
    """Simulate a multi-day match from ``entry`` (default: match start).

    ``predictor`` follows the simulator protocol (prepare(contexts) +
    predict(state, active_idx)); wrap with FactorPredictor for
    particle-filter conditions (one factor pair per simulation).
    """
    entry = entry or TestEntryState()
    rng = np.random.default_rng(seed)
    budget = setup.budget_balls
    if time_budget is None:
        time_budget = TimeBudget(
            lost_balls_samples={int(setup.scheduled_days or 5): np.zeros(1, dtype=np.int64)},
            scheduled_days=int(setup.scheduled_days or 5),
        )
    available = time_budget.sample_available(rng, n_sims, budget)
    bowled_before = (
        int(
            sum(t["legal_balls"] for t in entry.innings_totals)
            if entry.match_legal_balls_before_innings is None
            else entry.match_legal_balls_before_innings
        )
        + entry.legal_balls
    )
    # Condition on play already possible: available time must cover
    # balls already bowled (resample lost balls until it does, bounded).
    for _ in range(50):
        short = available < bowled_before
        if not short.any():
            break
        available[short] = time_budget.sample_available(rng, int(short.sum()), budget)
    available = np.maximum(available, bowled_before)
    state = TestSimulationState(setup, entry, n_sims, available_balls=available)
    prepare = getattr(predictor, "prepare", None)
    if callable(prepare):
        prepare(state.contexts)
    rates = follow_on_rates or DEFAULT_FOLLOW_ON_RATES

    output_reported = False
    for _step in range(max_attempts):
        active_idx = np.flatnonzero(state.active)
        if len(active_idx) == 0:
            break
        # Time expiry: no balls left in the sampled budget -> draw,
        # unless the innings already ended with a result (handled in
        # _finish_innings before this check on later steps).
        expired = active_idx[
            state.match_legal_balls[active_idx] >= state.available_balls[active_idx]
        ]
        if len(expired):
            # Record the unfinished innings totals for reporting.
            innings_idx = (state.innings_number[expired] - 1).astype(int)
            state.totals_runs[expired, innings_idx] = state.score[expired]
            state.totals_wickets[expired, innings_idx] = state.wickets[expired]
            state.totals_legal[expired, innings_idx] = state.legal_balls[expired]
            state.totals_team[expired, innings_idx] = state.batting_team[expired]
            state.outcome[expired] = DRAW
            state.active[expired] = False
            active_idx = np.flatnonzero(state.active)
            if len(active_idx) == 0:
                break
        # Over-boundary decisions.
        at_over_start = active_idx[state.legal_balls[active_idx] % 6 == 0]
        if len(at_over_start):
            declaring = _declaration_rows(state, at_over_start, aggression=declaration_aggression)
            # Do not declare before any ball of the innings / at entry
            # state with no balls bowled in this innings.
            declaring = declaring[state.legal_balls[declaring] > 0]
            if len(declaring):
                innings_idx = (state.innings_number[declaring] - 1).astype(int)
                state.declared[declaring, innings_idx] = True
                _finish_innings(state, declaring, rng, rates)
            active_idx = np.flatnonzero(state.active)
            if len(active_idx) == 0:
                continue
            at_over_start = active_idx[state.legal_balls[active_idx] % 6 == 0]
            need_bowler = at_over_start[state.bowler_idx[at_over_start] < 0]
            # Rows continuing after an over need a fresh bowler choice:
            # bowler_idx still holds last over's bowler at over start.
            continuing = at_over_start[
                (state.legal_balls[at_over_start] > 0)
                & (state.bowler_idx[at_over_start] >= 0)
                & (state.previous_bowler_idx[at_over_start] == state.bowler_idx[at_over_start])
            ]
            _choose_bowlers(state, np.unique(np.concatenate([need_bowler, continuing])))
        state._refresh_test_rows(active_idx)  # noqa: SLF001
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
        _apply_events(state, active_idx, classes, events)
        # Innings-end checks.
        batting_prev, other_total = state._team_totals(active_idx)  # noqa: SLF001
        target = other_total - batting_prev + 1
        innings_end = (state.wickets[active_idx] >= 10) | (
            (state.innings_number[active_idx] >= 4) & (state.score[active_idx] >= target)
        )
        if innings_end.any():
            _finish_innings(state, active_idx[innings_end], rng, rates)
    else:
        raise RuntimeError(f"Test simulations did not finish within {max_attempts} attempts")
    # Any rows still undecided (should not happen) are draws.
    state.outcome[state.outcome == UNDECIDED] = DRAW
    innings_runs = state.totals_runs.copy()
    innings_runs[state.totals_team < 0] = -1
    return TestMatchResult(
        setup=setup,
        entry=entry,
        outcome=state.outcome.copy(),
        innings_runs=innings_runs,
        innings_wickets=state.totals_wickets.copy(),
        innings_legal_balls=state.totals_legal.copy(),
        innings_team=state.totals_team.copy(),
        declared=state.declared.copy(),
        follow_on_enforced=state.follow_on_enforced.copy(),
        match_legal_balls=state.match_legal_balls.copy(),
        available_balls=state.available_balls.copy(),
    )
