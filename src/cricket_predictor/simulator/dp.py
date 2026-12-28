"""Exact dynamic-programming chase win/tie/loss probability (Milestone 9).

The Monte Carlo simulator estimates chase win probability from a few
thousand sampled innings, so the headline number carries roughly
+/-1% sampling noise. This module instead propagates the *distribution*
over match states forward ball by ball: every state branches over all
detailed events (the same empirical event table the simulator samples
from), identical aggregated states merge, and states whose total
probability mass falls below ``epsilon`` are pruned with the discarded
mass tracked and reported. There is no sampling anywhere, so the only
errors are (a) the tracked discarded mass, which bounds the pruning
error, and (b) the state aggregation below.

State aggregation: the full simulator state (every batter/bowler
figure, recent-ball buffers, previous-12 sequence) almost never
repeats, so exact merging on it explodes (measured: >140k states and
>3% discarded mass for a single over at epsilon=1e-7). States therefore
merge on the aggregated key

    (score, wickets, legal balls, striker, non-striker, next batter,
     striker-balls bucket, non-striker-balls bucket,
     partnership-balls bucket, striker prev-6-runs bucket)

and each merged state keeps the highest-probability arriving path's
full simulator row as its representative for the next-ball model. The
buckets keep merged paths' current-match figures similar, which is
what the representative approximation is sensitive to (see
reports/milestone-9-exact-dp.md for the design measurements, including
why a backward DP over aggregated states with synthetic representative
figures was rejected: it biased win probability by 0.02-0.05).

Applicability: the state count grows roughly exponentially in balls
remaining, so DP is only attempted inside a configurable endgame
window (default: last 12 legal balls). Earlier in a chase the caller
falls back to the Monte Carlo estimate and labels it as such. Extras
(wides/no-balls) are ordinary branches: they do not advance the legal
ball count, the target can be reached on them, and the propagation
runs for a bounded number of attempts with any residual mass counted
as discarded.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from cricket_predictor.evaluation.metrics import OUTCOME_CLASSES
from cricket_predictor.simulator.engine import (
    EVENT_FIELDS,
    EventTable,
    InitialState,
    InningsContext,
    Predictor,
    SimulationState,
)

# SimulationState array attributes copied when materialising child rows.
_STATE_ARRAYS: tuple[str, ...] = (
    "context_idx",
    "score",
    "wickets",
    "legal_balls",
    "striker_pos",
    "non_striker_pos",
    "next_batter_pos",
    "partnership_runs",
    "partnership_balls",
    "batter_fig",
    "batter_dismissed",
    "batter_recent_buffer",
    "batter_prev6",
    "batter_prev12",
    "bowler_fig",
    "bowler_recent_buffer",
    "bowler_prev6",
    "bowler_prev12",
    "bowler_spell_legal",
    "bowler_overs_since",
    "bowler_last_over",
    "bowler_idx",
    "attempts",
    "active",
    "seq_outcome",
    "seq_numeric",
    "seq_striker_pos",
    "seq_bowler_idx",
    "seq_len",
    "initial_score",
    "initial_wickets",
    "initial_batter_runs",
    "initial_bowler_wickets",
    "initial_bowler_conceded",
)


@dataclass(frozen=True)
class ExactChaseResult:
    """Win/tie/loss probabilities with pruning diagnostics.

    ``win``/``tie``/``loss`` are renormalised to sum to 1 over the
    retained mass; the unrenormalised values each lie within
    ``discarded_mass`` of the exact aggregated-DP values.
    """

    win: float
    tie: float
    loss: float
    discarded_mass: float
    peak_states: int
    total_states: int
    steps: int
    elapsed_seconds: float
    method: str = "exact-dp"


def _clone_rows(state: SimulationState, rows: np.ndarray) -> SimulationState:
    """Copy selected rows of a SimulationState into a new state."""
    new = object.__new__(SimulationState)
    new.contexts = state.contexts
    new.initial_states = state.initial_states
    new.max_batters = state.max_batters
    new.max_bowlers = state.max_bowlers
    new.schedules = state.schedules
    new.schedule_start_over = state.schedule_start_over
    for name in _STATE_ARRAYS:
        setattr(new, name, getattr(state, name)[rows].copy())
    override = getattr(state, "target_override", None)
    new.target_override = None if override is None else override[rows].copy()
    new.n = len(rows)
    return new


class _EventBranches:
    """Distinct detailed events with class-conditional probabilities."""

    def __init__(self, event_table: EventTable) -> None:
        classes: list[int] = []
        tuples: list[tuple[int, ...]] = []
        conditional: list[float] = []
        for class_index in range(len(OUTCOME_CLASSES)):
            for event, probability in event_table.conditional_probabilities(class_index).items():
                classes.append(class_index)
                tuples.append(event)
                conditional.append(probability)
        self.classes = np.array(classes, dtype=np.int64)
        self.conditional = np.array(conditional, dtype=np.float64)
        self.fields = {
            name: np.array([event[j] for event in tuples], dtype=np.int64)
            for j, name in enumerate(EVENT_FIELDS)
        }
        self.count = len(classes)


_BRANCH_CACHE: dict[int, tuple[EventTable, _EventBranches]] = {}


def warm_branch_cache(event_table: EventTable) -> _EventBranches:
    """Distinct-event branches, cached per event table.

    Building them sorts the full empirical event table (seconds), so
    they are computed once per table rather than per DP call.
    """
    cached = _BRANCH_CACHE.get(id(event_table))
    if cached is None or cached[0] is not event_table:
        branches = _EventBranches(event_table)
        _BRANCH_CACHE[id(event_table)] = (event_table, branches)
        return branches
    return cached[1]


def chase_win_probability_exact(
    context: InningsContext,
    predictor: Predictor,
    event_table: EventTable,
    initial: InitialState,
    *,
    epsilon: float = 1e-7,
    max_states: int = 60_000,
    branch_epsilon: float = 1e-12,
    chunk_parents: int = 2_000,
) -> ExactChaseResult:
    """Exact (aggregated-state DP) chase win/tie/loss probabilities.

    Raises ``ValueError`` if the context has no target. The caller is
    responsible for the applicability window (balls remaining); this
    function will run for any chase state but the state count grows
    exponentially in balls remaining, bounded only by ``max_states``
    pruning (whose mass is tracked in ``discarded_mass``).
    """
    if context.target_runs is None:
        raise ValueError("chase_win_probability_exact requires a target")
    started = time.monotonic()
    target = context.target_runs
    total_balls = context.total_legal_balls
    order_len = len(context.batting_order)
    branches = warm_branch_cache(event_table)
    ev = branches.fields

    prepare = getattr(predictor, "prepare", None)
    if callable(prepare):
        prepare([context])
    state = SimulationState([context], [1], [initial])
    weights = np.array([1.0])
    win = tie = loss = discarded = 0.0
    peak_states = 1
    total_states = 0
    balls_left = total_balls - initial.legal_balls
    max_steps = balls_left * 3 + 90
    step = 0
    for step in range(1, max_steps + 1):  # noqa: B007 - step reported in result
        if state.n == 0:
            break
        active = np.arange(state.n)
        state.ensure_bowler(active)
        probabilities = np.asarray(predictor.predict(state, active), dtype=np.float64)
        probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
        total_states += state.n

        child_keys: list[np.ndarray] = []
        child_weights: list[np.ndarray] = []
        child_parents: list[np.ndarray] = []
        child_events: list[np.ndarray] = []
        for start in range(0, state.n, chunk_parents):
            stop = min(start + chunk_parents, state.n)
            rows = slice(start, stop)
            child_w = weights[rows][:, None] * (
                probabilities[rows][:, branches.classes] * branches.conditional[None, :]
            )
            score2 = state.score[rows][:, None].astype(np.int64) + ev["runs_total"][None, :]
            wickets2 = state.wickets[rows][:, None].astype(np.int64) + ev["wicket"][None, :]
            legal2 = state.legal_balls[rows][:, None].astype(np.int64) + ev["legal"][None, :]
            striker = state.striker_pos[rows][:, None].astype(np.int64)
            non_striker = state.non_striker_pos[rows][:, None].astype(np.int64)
            crossed = ev["crossed"][None, :] == 1
            striker_end = np.where(crossed, non_striker, striker)
            non_end = np.where(crossed, striker, non_striker)
            dismissed = np.where(
                ev["striker_dismissed"][None, :] == 1,
                striker,
                np.where(ev["non_striker_dismissed"][None, :] == 1, non_striker, -1),
            )
            next_batter = state.next_batter_pos[rows][:, None].astype(np.int64)
            can_replace = (dismissed >= 0) & (wickets2 < 10) & (next_batter < order_len)
            striker_end = np.where(
                can_replace & (dismissed == striker_end), next_batter, striker_end
            )
            non_end = np.where(can_replace & (dismissed == non_end), next_batter, non_end)
            next2 = next_batter + can_replace.astype(np.int64)
            finished = (wickets2 >= 10) | (legal2 >= total_balls) | (score2 >= target)
            swap = (ev["legal"][None, :] == 1) & (legal2 % 6 == 0) & ~finished
            striker2 = np.where(swap, non_end, striker_end)
            non2 = np.where(swap, striker_end, non_end)

            if finished.any():
                finished_w = child_w[finished]
                finished_score = score2[finished]
                win += float(finished_w[finished_score >= target].sum())
                tie += float(finished_w[finished_score == target - 1].sum())
                loss += float(finished_w[finished_score < target - 1].sum())
            keep = ~finished & (child_w > branch_epsilon)
            discarded += float(child_w[~finished & ~keep].sum())
            if not keep.any():
                continue
            parent_local, event_idx = np.nonzero(keep)
            # Aggregation buckets from the child pair's figures (see
            # module docstring). Balls faced by position after the
            # event: striker's count grows if he faced the ball, the
            # non-striker's is unchanged, a replacement starts on 0.
            chunk_rows = np.arange(start, stop)
            striker_balls = state.batter_fig[
                chunk_rows, state.striker_pos[rows].astype(np.int64), 0
            ].astype(np.int64)
            non_balls = state.batter_fig[
                chunk_rows, state.non_striker_pos[rows].astype(np.int64), 0
            ].astype(np.int64)
            faced = (ev["wide"] == 0).astype(np.int64)
            striker_balls2 = striker_balls[:, None] + faced[None, :]

            striker_balls_child = np.where(
                striker2 == striker,
                striker_balls2,
                np.where(striker2 == non_striker, non_balls[:, None], 0),
            )
            non_balls_child = np.where(
                non2 == striker,
                striker_balls2,
                np.where(non2 == non_striker, non_balls[:, None], 0),
            )
            striker_bucket = np.minimum(striker_balls_child // 12, 3)
            non_bucket = np.minimum(non_balls_child // 12, 3)
            partnership_balls2 = np.where(
                ev["wicket"][None, :] == 1,
                0,
                state.partnership_balls[rows][:, None].astype(np.int64) + faced[None, :],
            )
            partnership_bucket = np.minimum(partnership_balls2 // 12, 3)
            prev6_runs = state.batter_prev6[
                chunk_rows, state.striker_pos[rows].astype(np.int64), 0
            ].astype(np.int64)
            prev6_bucket = np.minimum((prev6_runs[:, None] + ev["runs_batter"][None, :]) // 6, 3)
            key = (
                (((score2 * 16 + wickets2) * 256 + legal2) * 16 + striker2) * 16 + non2
            ) * 16 + next2
            key = ((key * 4 + striker_bucket) * 4 + non_bucket) * 4 + partnership_bucket
            key = key * 4 + prev6_bucket
            child_keys.append(key[keep])
            child_weights.append(child_w[keep])
            child_parents.append(parent_local + start)
            child_events.append(event_idx)
        if not child_keys:
            state = _clone_rows(state, np.empty(0, dtype=np.int64))
            weights = np.empty(0)
            break
        keys = np.concatenate(child_keys)
        merged_weights_all = np.concatenate(child_weights)
        parents = np.concatenate(child_parents)
        events_idx = np.concatenate(child_events)
        unique_keys, inverse = np.unique(keys, return_inverse=True)
        merged = np.bincount(inverse, weights=merged_weights_all)
        # Representative child per merged state: highest-weight arrival.
        order_desc = np.argsort(-merged_weights_all)
        _, first = np.unique(inverse[order_desc], return_index=True)
        representative = order_desc[first]
        # Prune by epsilon, then by the state cap; track discarded mass.
        keep_states = merged >= epsilon
        if not keep_states.all():
            discarded += float(merged[~keep_states].sum())
            unique_keys, merged, representative = (
                unique_keys[keep_states],
                merged[keep_states],
                representative[keep_states],
            )
        if len(merged) > max_states:
            top = np.argpartition(-merged, max_states)[:max_states]
            discarded += float(merged.sum() - merged[top].sum())
            merged, representative = merged[top], representative[top]
        if len(merged) == 0:
            state = _clone_rows(state, np.empty(0, dtype=np.int64))
            weights = np.empty(0)
            break
        child_state = _clone_rows(state, parents[representative])
        rep_events = events_idx[representative]
        child_state.apply_events(
            np.arange(child_state.n),
            branches.classes[rep_events],
            {name: ev[name][rep_events].astype(np.int16) for name in EVENT_FIELDS},
        )
        state = child_state
        weights = merged
        peak_states = max(peak_states, state.n)
    else:
        discarded += float(weights.sum())
    retained = win + tie + loss
    if retained <= 0:
        raise RuntimeError("Exact DP retained no probability mass")
    return ExactChaseResult(
        win=win / retained,
        tie=tie / retained,
        loss=loss / retained,
        discarded_mass=discarded,
        peak_states=peak_states,
        total_states=total_states,
        steps=step,
        elapsed_seconds=time.monotonic() - started,
    )
