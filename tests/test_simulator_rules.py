"""Simulator rule tests (Milestone 5): synthetic, deterministic, fast."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from cricket_predictor.evaluation.metrics import OUTCOME_CLASSES
from cricket_predictor.simulator.engine import (
    EventTable,
    InitialState,
    InningsContext,
    SimulationState,
    batter_summary,
    bowler_summary,
    bowling_schedule,
    innings_summary,
    simulate,
)


def make_context(**overrides) -> InningsContext:
    kwargs = {
        "batting_team": "A",
        "bowling_team": "B",
        "batting_order": tuple(f"bat{i}" for i in range(11)),
        "bowling_pool": tuple(f"bowl{i}" for i in range(5)),
    }
    kwargs.update(overrides)
    return InningsContext(**kwargs)


class FixedPredictor:
    """Returns the same probability vector for every delivery."""

    def __init__(self, probabilities: dict[str, float]) -> None:
        self.vector = np.array([probabilities.get(name, 0.0) for name in OUTCOME_CLASSES])
        self.vector = self.vector / self.vector.sum()

    def predict(self, state, active_idx):
        return np.tile(self.vector, (len(active_idx), 1))


class SequencePredictor:
    """Returns one-hot classes in sequence, one per delivery step."""

    def __init__(self, classes: list[str]) -> None:
        self.classes = classes
        self.step = 0

    def predict(self, state, active_idx):
        vector = np.zeros(len(OUTCOME_CLASSES))
        vector[OUTCOME_CLASSES.index(self.classes[self.step])] = 1.0
        self.step += 1
        return np.tile(vector, (len(active_idx), 1))


def apply_class(state: SimulationState, class_name: str) -> None:
    """Force one canonical event on row 0 of a state."""
    state.ensure_bowler(np.array([0]))
    classes = np.array([OUTCOME_CLASSES.index(class_name)])
    events = EventTable.canonical().sample(classes, np.random.default_rng(0))
    state.apply_events(np.array([0]), classes, events)


def test_strike_rotation_odd_even_and_over_end() -> None:
    state = SimulationState([make_context()], [1])
    apply_class(state, "1")  # odd runs: batters cross
    assert state.striker_pos[0] == 1
    apply_class(state, "2")  # even runs: striker stays
    assert state.striker_pos[0] == 1
    for _ in range(4):
        apply_class(state, "0")
    # Over complete (6 legal balls): ends swap back to the opener.
    assert state.legal_balls[0] == 6
    assert state.striker_pos[0] == 0
    assert state.score[0] == 3


def test_wide_and_no_ball_legality_and_figures() -> None:
    state = SimulationState([make_context()], [1])
    apply_class(state, "wide")
    assert state.legal_balls[0] == 0
    assert state.score[0] == 1
    assert state.batter_fig[0, 0, 0] == 0  # wide is not a ball faced
    assert state.bowler_fig[0, 0, 7] == 1  # bowler wides
    apply_class(state, "no_ball")
    assert state.legal_balls[0] == 0
    assert state.score[0] == 2
    assert state.batter_fig[0, 0, 0] == 1  # no-ball is a ball faced
    assert state.bowler_fig[0, 0, 8] == 1  # bowler no-balls
    assert state.bowler_fig[0, 0, 0] == 2  # attempts include extras


def test_wicket_brings_next_batter_and_resets_partnership() -> None:
    state = SimulationState([make_context()], [1])
    apply_class(state, "4")
    assert state.partnership_runs[0] == 4
    apply_class(state, "wicket")
    assert state.wickets[0] == 1
    assert state.striker_pos[0] == 2  # next batter takes the striker's end
    assert state.non_striker_pos[0] == 1
    assert state.partnership_runs[0] == 0
    assert state.batter_dismissed[0, 0]


def test_all_out_ends_innings() -> None:
    initial = InitialState(wickets=9, striker_pos=9, non_striker_pos=10, next_batter_pos=11)
    state = SimulationState([make_context()], [1], [initial])
    apply_class(state, "wicket")
    assert state.wickets[0] == 10
    assert not state.active[0]


def test_target_reached_mid_over_stops() -> None:
    context = make_context(innings_number=2, target_runs=10)
    initial = InitialState(score=9, legal_balls=61)
    result = simulate(
        [context],
        SequencePredictor(["1"]),
        EventTable.canonical(),
        n_sims=5,
        initial_states=[initial],
    )
    assert (result.final_score == 10).all()
    assert (result.legal_balls == 62).all()  # stopped mid-over
    assert result.chase_outcomes(0)["win"] == 1.0


@pytest.mark.parametrize(
    ("class_name", "score", "expected"),
    [("1", 149, "win"), ("0", 149, "tie"), ("wicket", 148, "loss")],
)
def test_last_ball_chase_outcomes(class_name: str, score: int, expected: str) -> None:
    context = make_context(innings_number=2, target_runs=150)
    initial = InitialState(
        score=score, wickets=5, legal_balls=119, striker_pos=5, non_striker_pos=6, next_batter_pos=7
    )
    result = simulate(
        [context],
        SequencePredictor([class_name]),
        EventTable.canonical(),
        n_sims=3,
        initial_states=[initial],
    )
    outcomes = result.chase_outcomes(0)
    assert outcomes[expected] == 1.0
    assert sum(outcomes.values()) == pytest.approx(1.0)


def test_bowling_plan_validation() -> None:
    consecutive = make_context(bowling_plan=("bowl0", "bowl0"))
    with pytest.raises(ValueError, match="consecutive"):
        bowling_schedule(consecutive, {}, 0, None)
    over_allocation = make_context(
        bowling_plan=(
            "bowl0",
            "bowl1",
            "bowl0",
            "bowl1",
            "bowl0",
            "bowl1",
            "bowl0",
            "bowl1",
            "bowl0",
        )
    )
    with pytest.raises(ValueError, match="allocation"):
        bowling_schedule(over_allocation, {}, 0, None)


def test_default_policy_rotates_five_bowlers_to_four_overs() -> None:
    schedule = bowling_schedule(make_context(), {}, 0, None)
    assert len(schedule) == 20
    assert all(a != b for a, b in zip(schedule, schedule[1:], strict=False))
    for bowler in make_context().bowling_pool:
        assert schedule.count(bowler) == 4


def test_partial_plan_extended_by_policy() -> None:
    context = make_context(bowling_plan=("bowl0", "bowl1", None))
    schedule = bowling_schedule(context, {}, 0, None)
    assert schedule[:2] == ["bowl0", "bowl1"]
    assert len(schedule) == 20
    assert all(a != b for a, b in zip(schedule, schedule[1:], strict=False))


def test_seed_reproducibility() -> None:
    predictor = FixedPredictor({"0": 0.35, "1": 0.4, "4": 0.12, "6": 0.05, "wicket": 0.08})
    first = simulate([make_context()], predictor, EventTable.canonical(), n_sims=200, seed=7)
    second = simulate([make_context()], predictor, EventTable.canonical(), n_sims=200, seed=7)
    third = simulate([make_context()], predictor, EventTable.canonical(), n_sims=200, seed=8)
    assert np.array_equal(first.final_score, second.final_score)
    assert not np.array_equal(first.final_score, third.final_score)


def test_next_over_stop_and_summaries() -> None:
    initial = InitialState(
        score=80, wickets=2, legal_balls=14, striker_pos=2, non_striker_pos=3, next_batter_pos=4
    )
    predictor = FixedPredictor({"0": 0.3, "1": 0.45, "4": 0.15, "wicket": 0.1})
    result = simulate(
        [make_context()],
        predictor,
        EventTable.canonical(),
        n_sims=500,
        seed=3,
        initial_states=[initial],
        stop_after_over=True,
    )
    assert (result.legal_balls == 18).all()  # end of the over in progress
    assert (result.stop_reason == "over_end").all()
    summary = innings_summary(result, 0)
    assert summary["additional_runs"]["mean"] > 0
    assert summary["additional_runs"]["p10"] <= summary["additional_runs"]["median"]
    batter = batter_summary(result, 0, 3)
    assert 0.0 <= batter["dismissal_probability"] <= 1.0
    bowler = bowler_summary(result, 0, "bowl0")
    assert bowler["additional_wickets"]["mean"] >= 0


def test_event_table_conditional_probabilities_sum_to_one() -> None:
    table = EventTable.canonical()
    for class_index in range(len(OUTCOME_CLASSES)):
        probabilities = table.conditional_probabilities(class_index)
        assert sum(probabilities.values()) == pytest.approx(1.0)


def _delivery_row(**overrides) -> dict:
    row = {
        "season": "2024",
        "is_super_over": False,
        "match_id": "m1",
        "innings_index": 1,
        "delivery_index_in_innings": 0,
        "legal_balls_before_in_over": 0,
        "runs_batter": 0,
        "runs_extras": 0,
        "runs_total": 0,
        "extras_byes": 0,
        "extras_leg_byes": 0,
        "extras_penalty": 0,
        "is_wide": False,
        "is_no_ball": False,
        "is_legal_delivery": True,
        "striker_id": "bat0",
        "non_striker_id": "bat1",
        "bowler_id": "bowl0",
        "dismissal_kinds": [],
        "players_out_ids": [],
    }
    row.update(overrides)
    return row


def test_event_table_from_deliveries_co_occurring_events() -> None:
    rows = [
        # Wide + stumping: class wide, striker dismissed, not legal.
        _delivery_row(
            delivery_index_in_innings=0,
            runs_extras=1,
            runs_total=1,
            is_wide=True,
            is_legal_delivery=False,
            dismissal_kinds=["stumped"],
            players_out_ids=["bat0"],
        ),
        _delivery_row(delivery_index_in_innings=1, striker_id="bat2"),
        # No-ball hit for four: class no_ball, batter runs 4, crossed even.
        _delivery_row(
            delivery_index_in_innings=2,
            runs_batter=4,
            runs_extras=1,
            runs_total=5,
            is_no_ball=True,
            is_legal_delivery=False,
            striker_id="bat2",
        ),
        _delivery_row(delivery_index_in_innings=3, striker_id="bat2"),
        # Run out of the non-striker with one run completed and batters
        # crossed during the second: new batter faces next.
        _delivery_row(
            delivery_index_in_innings=4,
            runs_batter=1,
            runs_total=1,
            striker_id="bat2",
            dismissal_kinds=["run out"],
            players_out_ids=["bat1"],
        ),
        _delivery_row(delivery_index_in_innings=5, striker_id="bat3", non_striker_id="bat2"),
    ]
    # Every class needs at least one event; add canonical fillers.
    for i, runs in enumerate([0, 1, 2, 3, 4, 5, 6]):
        rows.append(
            _delivery_row(
                delivery_index_in_innings=10 + i,
                runs_batter=runs,
                runs_total=runs,
                legal_balls_before_in_over=i % 6,
            )
        )
    rows.append(
        _delivery_row(
            delivery_index_in_innings=20,
            dismissal_kinds=["bowled"],
            players_out_ids=["bat0"],
        )
    )
    table = EventTable.from_deliveries(pl.DataFrame(rows))
    wide_events = table.conditional_probabilities(OUTCOME_CLASSES.index("wide"))
    assert any(event[9] == 1 and event[4] == 0 for event in wide_events)  # striker out, illegal
    no_ball_events = table.conditional_probabilities(OUTCOME_CLASSES.index("no_ball"))
    assert any(event[1] == 4 for event in no_ball_events)  # runs off the bat
    wicket_events = table.conditional_probabilities(OUTCOME_CLASSES.index("wicket"))
    # Non-striker run out with crossing derived from the next striker.
    assert any(event[10] == 1 and event[11] == 1 for event in wicket_events)
    for class_index in range(len(OUTCOME_CLASSES)):
        assert sum(table.conditional_probabilities(class_index).values()) == pytest.approx(1.0)
