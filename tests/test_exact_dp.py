"""Milestone 9 exact DP tests: synthetic, no network, no bundle.

Uses the phase-baseline predictor and canonical event table behind the
same protocols as production, so CI needs neither torch nor artifacts.
"""

from __future__ import annotations

import numpy as np
import pytest

from cricket_predictor.simulator.dp import chase_win_probability_exact
from cricket_predictor.simulator.engine import (
    EventTable,
    InitialState,
    InningsContext,
    simulate,
)
from cricket_predictor.simulator.predictors import PhaseBaselinePredictor

BATTERS = tuple(f"batter-{i}" for i in range(11))
BOWLERS = tuple(f"bowler-{i}" for i in range(6))
# dot, 1, 2, 3, 4, 5, 6, wicket, wide, no-ball
DISTRIBUTION = np.array([0.35, 0.35, 0.05, 0.01, 0.10, 0.0, 0.05, 0.05, 0.03, 0.01])


def _predictor() -> PhaseBaselinePredictor:
    return PhaseBaselinePredictor(
        {phase: DISTRIBUTION for phase in ("powerplay", "middle", "death")},
        DISTRIBUTION,
    )


def _context(target: int) -> InningsContext:
    return InningsContext(
        batting_team="Team A",
        bowling_team="Team B",
        batting_order=BATTERS,
        bowling_pool=BOWLERS,
        innings_number=2,
        target_runs=target,
    )


def _dp(target: int, initial: InitialState, **kwargs):
    return chase_win_probability_exact(
        _context(target), _predictor(), EventTable.canonical(), initial, **kwargs
    )


def test_dp_requires_target() -> None:
    context = InningsContext(
        batting_team="Team A",
        bowling_team="Team B",
        batting_order=BATTERS,
        bowling_pool=BOWLERS,
    )
    with pytest.raises(ValueError):
        chase_win_probability_exact(context, _predictor(), EventTable.canonical(), InitialState())


def test_dp_one_needed_off_one() -> None:
    # 1 needed off 1 ball, 9 wickets down: any scoring outcome (incl.
    # wide/no-ball) wins, a dot ties, a wicket ties (scores level).
    initial = InitialState(
        score=100,
        wickets=9,
        legal_balls=119,
        striker_pos=9,
        non_striker_pos=10,
        next_batter_pos=10,
    )
    result = _dp(101, initial)
    assert result.win + result.tie + result.loss == pytest.approx(1.0)
    assert result.discarded_mass < 1e-6
    # Canonical events: wide/no-ball score 1 and win outright.
    assert result.win > 0.55
    assert result.loss == pytest.approx(0.0, abs=1e-9)
    assert result.tie == pytest.approx(1.0 - result.win)


def test_dp_all_out_loss_and_tie() -> None:
    # 2 needed off 1, 9 down: wicket or dot loses, exactly 1 ties.
    initial = InitialState(
        score=100,
        wickets=9,
        legal_balls=119,
        striker_pos=9,
        non_striker_pos=10,
        next_batter_pos=10,
    )
    result = _dp(102, initial)
    assert result.win + result.tie + result.loss == pytest.approx(1.0)
    assert result.tie > 0.3  # single + wide/no-ball singles
    assert result.loss > 0.35  # dot + wicket


def test_dp_extras_do_not_consume_balls() -> None:
    # 1 needed off 1 with a wide-heavy predictor: wides win without a
    # legal ball, so win probability is high despite one ball left.
    distribution = np.array([0.10, 0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.80, 0.0])
    predictor = PhaseBaselinePredictor(
        {phase: distribution for phase in ("powerplay", "middle", "death")},
        distribution,
    )
    initial = InitialState(score=100, wickets=0, legal_balls=119)
    result = chase_win_probability_exact(_context(101), predictor, EventTable.canonical(), initial)
    assert result.win == pytest.approx(0.90, abs=0.01)
    assert result.tie == pytest.approx(0.10, abs=0.01)


def test_dp_matches_monte_carlo_small_state() -> None:
    # Phase predictor transition probabilities depend only on phase, so
    # aggregated DP and Monte Carlo estimate the same quantity; with a
    # generous epsilon the DP must agree within Monte Carlo error.
    initial = InitialState(
        score=156,
        wickets=6,
        legal_balls=108,
        striker_pos=6,
        non_striker_pos=7,
        next_batter_pos=8,
    )
    context = _context(181)
    result = chase_win_probability_exact(
        context, _predictor(), EventTable.canonical(), initial, epsilon=1e-8
    )
    mc = simulate(
        [context],
        _predictor(),
        EventTable.canonical(),
        n_sims=50_000,
        seed=7,
        initial_states=[initial],
    ).chase_outcomes(0)
    assert result.win == pytest.approx(mc["win"], abs=0.01)
    assert result.tie == pytest.approx(mc["tie"], abs=0.01)
    assert result.discarded_mass < 0.001


def test_dp_monotonic_in_runs_needed() -> None:
    initial = InitialState(
        score=156,
        wickets=6,
        legal_balls=108,
        striker_pos=6,
        non_striker_pos=7,
        next_batter_pos=8,
    )
    wins = [_dp(target, initial).win for target in (171, 176, 181, 186, 191)]
    assert wins == sorted(wins, reverse=True)
    assert wins[0] > wins[-1] + 0.2


def test_dp_pruning_tracks_discarded_mass() -> None:
    initial = InitialState(
        score=143,
        wickets=5,
        legal_balls=102,
        striker_pos=5,
        non_striker_pos=6,
        next_batter_pos=7,
    )
    coarse = _dp(181, initial, epsilon=1e-4, max_states=500)
    assert coarse.win + coarse.tie + coarse.loss == pytest.approx(1.0)
    assert coarse.discarded_mass > 0.0
    assert coarse.peak_states <= 500
