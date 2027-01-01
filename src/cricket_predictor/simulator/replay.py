"""Historical replay evaluation of the simulator (Milestone 5).

Protocol: replay eligible 2025 innings from the innings start with the
actual batting order and the actual bowler for each over bowled (oracle
bowling allocation; overs beyond the actual innings end, which simulated
innings may reach when the real chase/all-out ended early, are filled by
the default policy). Snapshots are as of each match date. The 2026 final
test season is filtered out of every table load and never touched.

Eligibility (defined before looking at coverage): first innings that
completed the full allocation (120 legal balls T20, 300 ODI) or were
all out, and chases scheduled for the full overs. Rain-truncated /
DLS-revised innings are excluded because simulating a full innings
against a truncated actual total would measure the weather, not the
model.

Gate: 80% innings-total intervals (10th-90th percentile of simulations)
should cover roughly 80% of held-out innings. "Roughly" is read against
binomial sampling noise at this innings count (about +/-8 points at two
standard errors); the coverage confidence interval is reported either
way. No tuning on 2025 is performed to force coverage.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from cricket_predictor.competitions import FORMAT_MAX_BOWLER_OVERS, FORMAT_OVERS, format_of
from cricket_predictor.evaluation.metrics import encode_outcomes
from cricket_predictor.features.build import FEATURE_COLUMNS
from cricket_predictor.logs import log_event
from cricket_predictor.models.neural import build_sequences
from cricket_predictor.simulator.engine import (
    EventTable,
    InningsContext,
    SimulationResult,
    SimulationState,
    simulate,
)
from cricket_predictor.simulator.predictors import (
    FeatureAssembler,
    LogisticPredictor,
    NeuralEnsemblePredictor,
    PhaseBaselinePredictor,
)
from cricket_predictor.simulator.snapshots import SnapshotBuilder

logger = logging.getLogger("cricket_predictor.simulator")

VALIDATION_SEASON = 2025


@dataclass
class ReplayInnings:
    """One historical innings: simulation context plus actual outcome."""

    context: InningsContext
    actual_runs: int
    actual_wickets: int
    actual_legal_balls: int
    actual_batter_runs: dict[int, int]  # batting-order position -> runs
    actual_bowler_wickets: dict[str, int]
    actual_bowler_conceded: dict[str, int]
    batting_order_actual_length: int


def load_tables(data_dir: str | Path) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Load matches/deliveries/features with 2026 filtered in the scan."""
    data = Path(data_dir)
    # Calendar cutoff: 2026 sealed across all competitions.
    matches = (
        pl.scan_parquet(data / "matches.parquet")
        .filter(pl.col("match_date") < pl.date(2026, 1, 1))
        .collect()
    )
    deliveries = (
        pl.scan_parquet(data / "deliveries.parquet")
        .filter(pl.col("match_date") < pl.date(2026, 1, 1))
        .collect()
    )
    features = (
        pl.scan_parquet(data / "features.parquet")
        .filter(pl.col("match_date") < pl.date(2026, 1, 1))
        .collect()
    )
    return matches, deliveries, features


def build_replay_innings(
    matches: pl.DataFrame,
    deliveries: pl.DataFrame,
    season_year: int = VALIDATION_SEASON,
    eligible_only: bool = True,
    max_innings_per_competition: int | None = None,
    seed: int = 42,
) -> list[ReplayInnings]:
    """Contexts + actuals for one calendar year's innings.

    Snapshots are attached as of each match date. With
    ``max_innings_per_competition`` the eligible innings are sampled
    deterministically (seeded) per competition, for pooled replay where
    every 2025 innings across 18 competitions is compute-bound.
    """
    if "competition_id" not in matches.columns:
        matches = matches.with_columns(pl.lit("ipl").alias("competition_id"))
    season_matches = matches.filter(pl.col("match_date").dt.year() == season_year).sort(
        ["match_date", "match_id"]
    )
    season_ids = season_matches["match_id"].to_list()
    deliveries_by_match: dict[str, list[dict[str, Any]]] = {}
    for row in (
        deliveries.filter((~pl.col("is_super_over")) & pl.col("match_id").is_in(season_ids))
        .sort(["match_id", "innings_index", "delivery_index_in_innings"])
        .to_dicts()
    ):
        deliveries_by_match.setdefault(row["match_id"], []).append(row)

    replay: list[ReplayInnings] = []
    for match in season_matches.to_dicts():
        match_deliveries = deliveries_by_match.get(match["match_id"], [])
        for innings_index in (1, 2):
            rows = [r for r in match_deliveries if r["innings_index"] == innings_index]
            if not rows:
                continue
            legal = sum(bool(r["is_legal_delivery"]) for r in rows)
            wickets = sum(r["wicket_count"] for r in rows)
            target = rows[0]["target_runs"] if innings_index == 2 else None
            target_overs = rows[0]["target_overs"] if innings_index == 2 else None
            match_format = match.get("format") or format_of(match.get("competition_id") or "ipl")
            scheduled_overs = FORMAT_OVERS[match_format]
            if eligible_only:
                if innings_index == 1 and not (legal == scheduled_overs * 6 or wickets == 10):
                    continue
                if innings_index == 2 and target_overs != scheduled_overs:
                    continue
            batting_team = rows[0]["innings_team"]
            bowling_team = rows[0]["bowling_team"]
            order: list[str] = []
            for row in rows:
                for player_id in (row["striker_id"], row["non_striker_id"]):
                    if player_id not in order:
                        order.append(player_id)
            actual_order_length = len(order)
            if actual_order_length > 11:
                # Substitute/concussion replacement batted: the engine
                # models a fixed XI, so the innings is not replayable.
                continue
            squad = (
                match["team_1_player_ids"]
                if batting_team == match["team_1"]
                else match["team_2_player_ids"]
            ) or []
            order_full = (order + [p for p in squad if p not in order])[:11]
            pool: list[str] = []
            plan: list[str | None] = []
            for over in range(scheduled_overs):
                over_rows = [r for r in rows if r["over_index"] == over]
                plan.append(over_rows[0]["bowler_id"] if over_rows else None)
                for row in over_rows:
                    if row["bowler_id"] not in pool:
                        pool.append(row["bowler_id"])
            # Simulations may outlast the actual innings (early chase /
            # all-out), needing overs from bowlers who never bowled in
            # reality; the rest of the bowling squad joins the pool after
            # the actual bowlers in priority order.
            bowling_squad = (
                match["team_2_player_ids"]
                if batting_team == match["team_1"]
                else match["team_1_player_ids"]
            ) or []
            pool_full = pool + [p for p in bowling_squad if p not in pool]
            context = InningsContext(
                batting_team=batting_team,
                bowling_team=bowling_team,
                competition=match.get("competition_id") or "ipl",
                batting_order=tuple(order_full),
                bowling_pool=tuple(pool_full),
                venue_id=match["venue_id"],
                season_start_year=int(str(match.get("season") or season_year)[:4]),
                rules_version=match["rules_version"],
                toss_decision=match["toss_decision"],
                batting_team_won_toss=match["toss_winner"] == batting_team,
                innings_number=innings_index,
                target_runs=target,
                total_legal_balls=scheduled_overs * 6,
                max_bowler_overs=FORMAT_MAX_BOWLER_OVERS[match_format],
                match_format=match_format,
                bowling_plan=tuple(plan),
                bowler_priority=tuple(pool_full),
                match_id=match["match_id"],
                match_date=str(match["match_date"]),
            )
            batter_runs: dict[int, int] = {}
            for row in rows:
                position = order_full.index(row["striker_id"])
                batter_runs[position] = batter_runs.get(position, 0) + row["runs_batter"]
            bowler_wickets: dict[str, int] = {}
            bowler_conceded: dict[str, int] = {}
            for row in rows:
                kinds = row["dismissal_kinds"] or []
                bowler_wicket = any(
                    kind
                    in {"bowled", "caught", "caught and bowled", "lbw", "stumped", "hit wicket"}
                    for kind in kinds
                )
                conceded = (
                    row["runs_total"]
                    - (row["extras_byes"] or 0)
                    - (row["extras_leg_byes"] or 0)
                    - (row["extras_penalty"] or 0)
                )
                bowler_wickets[row["bowler_id"]] = bowler_wickets.get(row["bowler_id"], 0) + int(
                    bowler_wicket
                )
                bowler_conceded[row["bowler_id"]] = (
                    bowler_conceded.get(row["bowler_id"], 0) + conceded
                )
            replay.append(
                ReplayInnings(
                    context=context,
                    actual_runs=sum(r["runs_total"] for r in rows),
                    actual_wickets=wickets,
                    actual_legal_balls=legal,
                    actual_batter_runs=batter_runs,
                    actual_bowler_wickets=bowler_wickets,
                    actual_bowler_conceded=bowler_conceded,
                    batting_order_actual_length=actual_order_length,
                )
            )
    if max_innings_per_competition is not None:
        rng = np.random.default_rng(seed)
        by_competition: dict[str, list[ReplayInnings]] = {}
        for innings in replay:
            by_competition.setdefault(innings.context.competition, []).append(innings)
        sampled: list[ReplayInnings] = []
        for competition_id in sorted(by_competition):
            group = by_competition[competition_id]
            if len(group) > max_innings_per_competition:
                chosen = rng.choice(len(group), size=max_innings_per_competition, replace=False)
                group = [group[i] for i in sorted(chosen.tolist())]
            sampled.extend(group)
        replay = sampled
    _attach_snapshots(replay, matches, deliveries)
    return replay


def _attach_snapshots(
    replay: list[ReplayInnings], matches: pl.DataFrame, deliveries: pl.DataFrame
) -> None:
    """Attach as-of-match snapshot bundles via one prior-state pass."""
    by_match: dict[str, list[ReplayInnings]] = {}
    for innings in replay:
        assert innings.context.match_id is not None
        by_match.setdefault(innings.context.match_id, []).append(innings)
    builder = SnapshotBuilder(matches, deliveries)
    remaining = set(by_match)
    for _date, batch, provider in builder.date_batches():
        for match in batch:
            if match["match_id"] not in remaining:
                continue
            for innings in by_match[match["match_id"]]:
                context = innings.context
                # Milestone 14: same effective XI (incl. deterministic
                # masking) the feature builder used for this match.
                batting_xi, batting_known = provider._prior.effective_xi(  # noqa: SLF001
                    match, context.batting_team, "bat"
                )
                bowling_xi, bowling_known = provider._prior.effective_xi(  # noqa: SLF001
                    match, context.bowling_team, "bowl"
                )
                bundle = provider.bundle_for(
                    context.batting_order,
                    context.bowling_pool,
                    context.venue_id,
                    context.batting_team,
                    context.bowling_team,
                    competition_id=context.competition,
                    batting_xi=list(batting_xi),
                    bowling_xi=list(bowling_xi),
                )
                object.__setattr__(context, "snapshot", bundle)
                object.__setattr__(context, "batting_xi", tuple(batting_xi))
                object.__setattr__(context, "bowling_xi", tuple(bowling_xi))
                object.__setattr__(context, "batting_xi_known", batting_known)
                object.__setattr__(context, "bowling_xi_known", bowling_known)
                object.__setattr__(context, "match_date", match["match_date"].isoformat())
            remaining.discard(match["match_id"])
        if not remaining:
            break
    if remaining:
        raise ValueError(f"Snapshot pass did not reach matches: {sorted(remaining)}")


# ---------------------------------------------------------------------------
# Feature-assembler validation against features.parquet
# ---------------------------------------------------------------------------


def validate_assembler(
    replay: list[ReplayInnings],
    deliveries: pl.DataFrame,
    features: pl.DataFrame,
    n_innings: int = 12,
) -> dict[str, Any]:
    """Replay real innings through the state machine, comparing features.

    For each sampled innings, every delivery's assembled feature row is
    compared with the Milestone 2 row in ``features.parquet`` before the
    actual event is applied. Also compares the GRU sequence buffers with
    ``build_sequences``. Exact agreement is expected; any column that
    differs is reported with its worst absolute difference.
    """
    assembler = FeatureAssembler()
    numeric_worst: dict[str, float] = {}
    nan_mismatches: dict[str, int] = {}
    categorical_mismatches: dict[str, int] = {}
    sequence_mismatches = 0
    rows_checked = 0
    # Sample across competitions first (one innings each), then fill.
    sampled: list[ReplayInnings] = []
    seen_competitions: set[str] = set()
    for innings in replay:
        if innings.context.competition not in seen_competitions:
            sampled.append(innings)
            seen_competitions.add(innings.context.competition)
        if len(sampled) >= n_innings:
            break
    if len(sampled) < n_innings:
        for innings in replay:
            if innings not in sampled:
                sampled.append(innings)
            if len(sampled) >= n_innings:
                break
    for innings in sampled:
        context = innings.context
        assembler.prepare([context])
        state = SimulationState([context], [1])
        delivery_rows = (
            deliveries.filter(
                (pl.col("match_id") == context.match_id)
                & (pl.col("innings_index") == context.innings_number)
                & (~pl.col("is_super_over"))
            )
            .sort("delivery_index_in_innings")
            .to_dicts()
        )
        feature_frame = features.filter(
            (pl.col("match_id") == context.match_id)
            & (pl.col("innings_index") == context.innings_number)
            & (~pl.col("is_super_over"))
        ).sort("delivery_index_in_innings")
        feature_rows = feature_frame.to_dicts()
        sequences = build_sequences(feature_frame)
        bowler_index = {bowler: i for i, bowler in enumerate(context.bowling_pool)}
        for position, (delivery, feature_row) in enumerate(
            zip(delivery_rows, feature_rows, strict=True)
        ):
            active = np.array([0])
            state.ensure_bowler(active)
            actual_bowler = bowler_index[delivery["bowler_id"]]
            if state.bowler_idx[0] != actual_bowler:
                # Mid-over bowler change (injury/illness): the oracle
                # plan names the over's first bowler, so point the
                # state at the actual bowler with spell bookkeeping.
                over = int(state.legal_balls[0]) // 6
                last_over = int(state.bowler_last_over[0, actual_bowler])
                if last_over < 0:
                    state.bowler_overs_since[0, actual_bowler] = -1
                    state.bowler_spell_legal[0, actual_bowler] = 0
                else:
                    gap = over - last_over
                    state.bowler_overs_since[0, actual_bowler] = gap - 1
                    if gap > 2:
                        state.bowler_spell_legal[0, actual_bowler] = 0
                state.bowler_last_over[0, actual_bowler] = over
                state.bowler_idx[0] = actual_bowler
            assembled = assembler.assemble(state, active)
            rows_checked += 1
            for column in FEATURE_COLUMNS:
                expected = feature_row[column]
                actual = assembled[column][0]
                if (
                    isinstance(expected, (str, bool))
                    or expected is None
                    and isinstance(actual, (str, bool))
                ):
                    if str(expected) != str(actual):
                        categorical_mismatches[column] = categorical_mismatches.get(column, 0) + 1
                    continue
                expected_value = np.nan if expected is None else float(expected)
                actual_value = float(actual)
                if np.isnan(expected_value) != np.isnan(actual_value):
                    nan_mismatches[column] = nan_mismatches.get(column, 0) + 1
                elif not np.isnan(expected_value):
                    diff = abs(expected_value - actual_value)
                    if diff > numeric_worst.get(column, 0.0):
                        numeric_worst[column] = diff
            if not np.array_equal(state.seq_outcome[0], sequences["seq_outcome"][position]):
                sequence_mismatches += 1
            if int(state.seq_len[0]) != int(sequences["seq_len"][position]):
                sequence_mismatches += 1
            # Apply the actual event.
            kinds = delivery["dismissal_kinds"] or []
            players_out = delivery["players_out_ids"] or []
            striker_dismissed = delivery["striker_id"] in players_out and (
                "retired hurt" not in kinds
            )
            non_striker_dismissed = delivery["non_striker_id"] in players_out and (
                "retired hurt" not in kinds
            )
            wicket = any(kind != "retired hurt" for kind in kinds)
            over_end = bool(delivery["is_legal_delivery"]) and (
                delivery["legal_balls_before_in_over"] == 5
            )
            next_row = None
            if position + 1 < len(delivery_rows):
                nxt = delivery_rows[position + 1]
                next_row = {
                    "match_id": nxt["match_id"],
                    "innings_index": nxt["innings_index"],
                    "striker_id": nxt["striker_id"],
                }
            crossed = EventTable._derive_crossed(
                next_row,
                {
                    "match_id": delivery["match_id"],
                    "innings_index": delivery["innings_index"],
                    "striker_id": delivery["striker_id"],
                    "non_striker_id": delivery["non_striker_id"],
                    "runs_batter": delivery["runs_batter"],
                    "extras_byes": delivery["extras_byes"] or 0,
                    "extras_leg_byes": delivery["extras_leg_byes"] or 0,
                },
                striker_dismissed,
                non_striker_dismissed,
                wicket,
                over_end,
            )
            conceded = (
                delivery["runs_total"]
                - (delivery["extras_byes"] or 0)
                - (delivery["extras_leg_byes"] or 0)
                - (delivery["extras_penalty"] or 0)
            )
            event = {
                "runs_total": delivery["runs_total"],
                "runs_batter": delivery["runs_batter"],
                "runs_extras": delivery["runs_extras"],
                "conceded": conceded,
                "legal": int(bool(delivery["is_legal_delivery"])),
                "wide": int(bool(delivery["is_wide"])),
                "no_ball": int(bool(delivery["is_no_ball"])),
                "wicket": int(wicket),
                "bowler_wicket": int(
                    any(
                        kind
                        in {
                            "bowled",
                            "caught",
                            "caught and bowled",
                            "lbw",
                            "stumped",
                            "hit wicket",
                        }
                        for kind in kinds
                    )
                ),
                "striker_dismissed": int(striker_dismissed),
                "non_striker_dismissed": int(non_striker_dismissed),
                "crossed": int(crossed),
            }
            assert state.bowler_idx[0] == bowler_index[delivery["bowler_id"]]
            classes = encode_outcomes([feature_row["label_outcome_class"]])
            state.apply_events(
                active,
                classes,
                {name: np.array([value], dtype=np.int16) for name, value in event.items()},
            )
    worst_columns = {column: diff for column, diff in sorted(numeric_worst.items()) if diff > 1e-9}
    return {
        "innings_sampled": len(sampled),
        "rows_checked": rows_checked,
        "feature_columns_compared": len(FEATURE_COLUMNS),
        "numeric_columns_with_diff_over_1e-9": worst_columns,
        "max_numeric_abs_diff": max(numeric_worst.values(), default=0.0),
        "nan_mismatches": nan_mismatches,
        "categorical_mismatches": categorical_mismatches,
        "sequence_mismatches": sequence_mismatches,
    }


# ---------------------------------------------------------------------------
# Replay evaluation
# ---------------------------------------------------------------------------


def _interval_coverage(
    simulated: np.ndarray, actual: float, lower_q: float, upper_q: float
) -> tuple[bool, float, float]:
    lower, upper = np.quantile(simulated, [lower_q, upper_q])
    return bool(lower <= actual <= upper), float(lower), float(upper)


def evaluate_replay(
    replay: list[ReplayInnings],
    predictor: Any,
    event_table: EventTable,
    sims_per_innings: int = 1000,
    seed: int = 42,
    target_batch_sims: int = 4096,
) -> dict[str, Any]:
    """Simulate every replay innings and compute coverage metrics."""
    contexts_per_chunk = max(1, target_batch_sims // sims_per_innings)
    per_innings: list[dict[str, Any]] = []
    started = time.monotonic()
    for chunk_start in range(0, len(replay), contexts_per_chunk):
        chunk = replay[chunk_start : chunk_start + contexts_per_chunk]
        result = simulate(
            [innings.context for innings in chunk],
            predictor,
            event_table,
            sims_per_context=[sims_per_innings] * len(chunk),
            seed=seed + chunk_start,
        )
        for context_index, innings in enumerate(chunk):
            per_innings.append(_summarise_replay_innings(result, context_index, innings))
    runtime = time.monotonic() - started
    return {
        "sims_per_innings": sims_per_innings,
        "n_innings": len(replay),
        "runtime_seconds": runtime,
        "metrics": _aggregate_replay_metrics(per_innings),
        "per_innings": per_innings,
    }


def _summarise_replay_innings(
    result: SimulationResult, context_index: int, innings: ReplayInnings
) -> dict[str, Any]:
    rows = result.rows_for_context(context_index)
    totals = result.final_score[rows].astype(np.float64)
    summary: dict[str, Any] = {
        "match_id": innings.context.match_id,
        "competition_id": innings.context.competition,
        "innings_number": innings.context.innings_number,
        "actual_runs": innings.actual_runs,
        "actual_wickets": innings.actual_wickets,
        "sim_mean_runs": float(totals.mean()),
        "sim_median_runs": float(np.median(totals)),
        "sim_sd_runs": float(totals.std()),
    }
    for label, lower_q, upper_q in (("50", 0.25, 0.75), ("80", 0.1, 0.9), ("95", 0.025, 0.975)):
        covered, lower, upper = _interval_coverage(totals, innings.actual_runs, lower_q, upper_q)
        summary[f"covered_{label}"] = covered
        summary[f"interval_{label}_lower"] = lower
        summary[f"interval_{label}_upper"] = upper
        summary[f"interval_{label}_width"] = upper - lower
    if innings.context.target_runs is not None:
        outcomes = result.chase_outcomes(context_index)
        summary["target_runs"] = innings.context.target_runs
        summary["p_win"] = outcomes["win"]
        summary["p_tie"] = outcomes["tie"]
        summary["p_loss"] = outcomes["loss"]
        summary["actual_win"] = int(innings.actual_runs >= innings.context.target_runs)
    batter_records = []
    for position in range(innings.batting_order_actual_length):
        simulated = result.batter_additional_runs[rows, position].astype(np.float64)
        actual = innings.actual_batter_runs.get(position, 0)
        covered, lower, upper = _interval_coverage(simulated, actual, 0.1, 0.9)
        batter_records.append(
            {
                "position": position + 1,
                "actual_runs": actual,
                "sim_mean_runs": float(simulated.mean()),
                "covered_80": covered,
                "interval_80_lower": lower,
                "interval_80_upper": upper,
            }
        )
    summary["batters"] = batter_records
    bowler_records = []
    for bowler_id in innings.actual_bowler_wickets:
        index = innings.context.bowling_pool.index(bowler_id)
        simulated = result.bowler_additional_wickets[rows, index].astype(np.float64)
        actual = innings.actual_bowler_wickets.get(bowler_id, 0)
        covered, lower, upper = _interval_coverage(simulated, actual, 0.1, 0.9)
        bowler_records.append(
            {
                "bowler_id": bowler_id,
                "actual_wickets": actual,
                "sim_mean_wickets": float(simulated.mean()),
                "covered_80": covered,
                "interval_80_lower": lower,
                "interval_80_upper": upper,
            }
        )
    summary["bowlers"] = bowler_records
    return summary


def _wilson_interval(successes: int, total: int) -> tuple[float, float]:
    if total == 0:
        return (0.0, 1.0)
    proportion = successes / total
    z = 1.96
    denominator = 1 + z * z / total
    centre = (proportion + z * z / (2 * total)) / denominator
    half = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total))
    return (centre - half / denominator, centre + half / denominator)


def _aggregate_replay_metrics(per_innings: list[dict[str, Any]]) -> dict[str, Any]:
    metrics: dict[str, Any] = {"n_innings": len(per_innings)}
    for label in ("50", "80", "95"):
        covered = sum(int(row[f"covered_{label}"]) for row in per_innings)
        low, high = _wilson_interval(covered, len(per_innings))
        metrics[f"coverage_{label}"] = covered / len(per_innings)
        metrics[f"coverage_{label}_ci95"] = [low, high]
        metrics[f"mean_interval_{label}_width"] = float(
            np.mean([row[f"interval_{label}_width"] for row in per_innings])
        )
    metrics["total_bias_mean_sim_minus_actual"] = float(
        np.mean([row["sim_mean_runs"] - row["actual_runs"] for row in per_innings])
    )
    metrics["total_mae_of_sim_mean"] = float(
        np.mean([abs(row["sim_mean_runs"] - row["actual_runs"]) for row in per_innings])
    )
    metrics["mean_sim_sd_runs"] = float(np.mean([row["sim_sd_runs"] for row in per_innings]))
    for innings_number in (1, 2):
        subset = [r for r in per_innings if r["innings_number"] == innings_number]
        if subset:
            metrics[f"coverage_80_innings_{innings_number}"] = float(
                np.mean([row["covered_80"] for row in subset])
            )
            metrics[f"bias_innings_{innings_number}"] = float(
                np.mean([row["sim_mean_runs"] - row["actual_runs"] for row in subset])
            )
    chases = [row for row in per_innings if "p_win" in row]
    if chases:
        p_win = np.array([row["p_win"] for row in chases])
        actual_win = np.array([row["actual_win"] for row in chases], dtype=np.float64)
        clipped = np.clip(p_win, 1e-6, 1 - 1e-6)
        metrics["n_chases"] = len(chases)
        metrics["chase_win_log_loss"] = float(
            -np.mean(actual_win * np.log(clipped) + (1 - actual_win) * np.log(1 - clipped))
        )
        metrics["chase_win_brier"] = float(np.mean((p_win - actual_win) ** 2))
        metrics["chase_mean_p_win"] = float(p_win.mean())
        metrics["chase_actual_win_rate"] = float(actual_win.mean())
    batters = [record for row in per_innings for record in row["batters"]]
    metrics["batter_n"] = len(batters)
    metrics["batter_coverage_80"] = float(np.mean([r["covered_80"] for r in batters]))
    metrics["batter_bias_mean_sim_minus_actual"] = float(
        np.mean([r["sim_mean_runs"] - r["actual_runs"] for r in batters])
    )
    bowlers = [record for row in per_innings for record in row["bowlers"]]
    metrics["bowler_n"] = len(bowlers)
    metrics["bowler_wickets_coverage_80"] = float(np.mean([r["covered_80"] for r in bowlers]))
    metrics["bowler_wickets_bias_mean_sim_minus_actual"] = float(
        np.mean([r["sim_mean_wickets"] - r["actual_wickets"] for r in bowlers])
    )
    return metrics


# ---------------------------------------------------------------------------
# Full evaluation run + report
# ---------------------------------------------------------------------------


def evaluate_simulator_from_parquet(
    data_dir: str | Path = "data/processed",
    output_dir: str | Path = "artifacts/milestone-5",
    report_path: str | Path = "reports/milestone-5-simulator.md",
    sims_per_innings: int = 1000,
    seed: int = 42,
    threads: int = 2,
    neural_artifact_dir: str | Path = "artifacts/milestone-4",
    logistic_artifact_dir: str | Path = "artifacts/milestone-3",
    timing_sims: int = 10_000,
) -> dict[str, Any]:
    """Run assembler validation, replay evaluation, timings; write report."""
    started = time.monotonic()
    matches, deliveries, features = load_tables(data_dir)
    replay = build_replay_innings(matches, deliveries)
    validation = validate_assembler(replay, deliveries, features)
    # Pre-2025 calendar cutoff: straddle seasons (BBL 2024/25) must not
    # leak January 2025 validation deliveries into the event table.
    event_table = EventTable.from_deliveries(deliveries, max_match_date=date(2025, 1, 1))
    phase_predictor = PhaseBaselinePredictor.from_features(features)
    neural_predictor = NeuralEnsemblePredictor.from_artifacts(
        Path(data_dir) / "features.parquet", neural_artifact_dir, threads=threads
    )
    log_event(
        logger,
        logging.INFO,
        "job.progress",
        f"Replay: {len(replay)} eligible 2025 innings, {sims_per_innings} sims each",
    )
    neural_replay = evaluate_replay(
        replay, neural_predictor, event_table, sims_per_innings=sims_per_innings, seed=seed
    )
    log_event(
        logger,
        logging.INFO,
        "job.progress",
        f"Neural replay done in {neural_replay['runtime_seconds']:.0f}s",
    )
    phase_replay = evaluate_replay(
        replay,
        phase_predictor,
        event_table,
        sims_per_innings=sims_per_innings,
        seed=seed + 1000,
    )
    log_event(
        logger,
        logging.INFO,
        "job.progress",
        f"Phase replay done in {phase_replay['runtime_seconds']:.0f}s",
    )

    timings: dict[str, float] = {}
    timing_context = replay[0].context
    predictors: dict[str, Any] = {"phase": phase_predictor, "neural": neural_predictor}
    with contextlib.suppress(FileNotFoundError):
        predictors["logistic"] = LogisticPredictor.from_artifacts(logistic_artifact_dir)
    for name, predictor in predictors.items():
        timing_started = time.monotonic()
        simulate([timing_context], predictor, event_table, n_sims=timing_sims, seed=seed)
        timings[name] = time.monotonic() - timing_started
        log_event(
            logger,
            logging.INFO,
            "job.progress",
            f"Timing {name}: {timing_sims} sims in {timings[name]:.1f}s",
        )

    outcome: dict[str, Any] = {
        "sims_per_innings": sims_per_innings,
        "seed": seed,
        "n_eligible_innings": len(replay),
        "assembler_validation": validation,
        "event_table_counts": event_table.counts,
        "neural": {k: v for k, v in neural_replay.items() if k != "per_innings"},
        "phase": {k: v for k, v in phase_replay.items() if k != "per_innings"},
        "timings_seconds": timings,
        "timing_sims": timing_sims,
        "runtime_seconds": time.monotonic() - started,
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(outcome, indent=2, sort_keys=True) + "\n")
    innings_frame = pl.DataFrame(
        [
            {key: value for key, value in row.items() if key not in ("batters", "bowlers")}
            for row in neural_replay["per_innings"]
        ]
    )
    innings_frame.write_parquet(output / "replay_innings.parquet")
    report = Path(report_path)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(render_simulator_report(outcome))
    outcome["report_path"] = str(report)
    outcome["output_dir"] = str(output)
    return outcome


def _fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def render_simulator_report(outcome: dict[str, Any]) -> str:
    """Render the committed Milestone 5 report from a real evaluation run."""
    neural = outcome["neural"]["metrics"]
    phase = outcome["phase"]["metrics"]
    validation = outcome["assembler_validation"]
    coverage = neural["coverage_80"]
    ci_low, ci_high = neural["coverage_80_ci95"]
    gate_passed = abs(coverage - 0.80) <= 0.08
    timings = outcome["timings_seconds"]
    lines = [
        "# Milestone 5 — Monte Carlo simulator",
        "",
        "Generated by `cricket-predictor evaluate-simulator` from the canonical "
        "Parquet tables and Milestone 3/4 artifacts. Numbers below are from the "
        "real run; regenerate rather than editing by hand.",
        "",
        "## Design",
        "",
        "- Vectorised NumPy state machine (`src/cricket_predictor/simulator/`): "
        "a batch of simulations (across one or many innings contexts) is stepped "
        "delivery by delivery, deterministic for a fixed seed. State tracks "
        "score/wickets/legal balls, striker/non-striker and batting order, "
        "per-batter and per-bowler current-match figures, partnership, spell, "
        "previous-6/12 summaries and the previous-12 sequence for the GRU.",
        "- Two-stage delivery generation: a predictor returns probabilities over "
        "the 10 simplified outcome classes, then a detailed event (runs "
        "breakdown, extras, dismissal, strike crossing) is sampled from the "
        "empirical conditional distribution of that class in pre-2025 "
        "deliveries. Wides that stump, no-balls hit for four and run outs with "
        "runs completed therefore occur at historical rates. Strike crossing "
        "is derived from the actual next delivery, not assumed from parity. "
        "The conditional-head model (PLAN.md Section 5) remains deferred.",
        "- Rules: strike rotation on crossing runs and at over end, "
        "wides/no-balls not legal, innings ends at 10 wickets / 120 legal "
        "balls / target reached mid-over, level scores in a chase are a tie "
        "(no super over), bowler allocation limit (4 overs) and no consecutive "
        "overs validated in supplied plans and enforced by the default "
        "rotation policy, next batter in order. Retired hurt (excluded from "
        "the event table; 15 pre-2025 deliveries) and Impact Player "
        "substitutions are deferred.",
        "- Predictors: phase baseline (M1), logistic regression (M2) and the "
        "neural ensemble (M4, production candidate) behind one batch protocol. "
        "Model predictors rebuild the Milestone 2 features per simulated "
        "state: match/current-match columns from the simulated state, "
        "career/form/matchup/venue/team columns from the prior-match snapshot "
        "bundle as of the match date (fixed during the match by Milestone 2 "
        "design). Neural checkpoints store weights only, so the encoder and "
        "vocabularies are refit deterministically on pre-2025 rows and "
        "verified against the artifact.",
        "- Entry points: innings from the start, arbitrary mid-innings state, "
        "and next-over-only. Outputs are raw arrays plus distribution "
        "summaries: innings total, wickets, win/tie/loss, next-over runs/"
        "wickets, per-batter additional runs with dismissal and 50/100 "
        "probabilities, per-bowler additional wickets/runs.",
        "",
        "## Feature-assembler validation",
        "",
        f"Replayed {validation['innings_sampled']} real 2025 innings through the "
        f"state machine with forced actual events and compared all "
        f"{validation['feature_columns_compared']} assembled feature columns "
        f"against `features.parquet` on {validation['rows_checked']} deliveries: "
        f"max numeric absolute difference {_fmt(validation['max_numeric_abs_diff'], 6)}, "
        f"columns differing by more than 1e-9: "
        f"{validation['numeric_columns_with_diff_over_1e-9'] or 'none'}, "
        f"null-pattern mismatches: {validation['nan_mismatches'] or 'none'}, "
        f"categorical mismatches: {validation['categorical_mismatches'] or 'none'}, "
        f"GRU sequence mismatches vs `build_sequences`: "
        f"{validation['sequence_mismatches']}.",
        "",
        "## Replay protocol",
        "",
        f"- Eligible held-out innings: {outcome['n_eligible_innings']} of 146 in "
        "2025 (first innings completing 120 legal balls or all out; chases "
        "scheduled for 20 overs). Rain-truncated innings are excluded: "
        "simulating a full innings against a truncated actual total would "
        "measure the weather, not the model.",
        f"- {outcome['sims_per_innings']} simulations per innings from the "
        "innings start, actual batting order (tail completed from the squad "
        "list where batters did not bat) and actual bowler per over bowled "
        "(oracle bowling allocation). Overs beyond the actual innings end, "
        "which simulations reach when the real chase/all-out ended early, are "
        "filled by the default rotation policy from the rest of the bowling "
        "squad, respecting allocation limits.",
        "- Snapshots as of each match date; event table and phase distributions "
        "from pre-2025 deliveries only; 2026 filtered out of every load and "
        "never touched. No tuning on 2025.",
        "",
        "## Results (2025 replay)",
        "",
        "| Predictor | 50% cov. | 80% cov. | 95% cov. | Mean 80% width | "
        "Bias (sim-actual) | Chase win log loss | Chase Brier |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in (("Neural ensemble (M4)", neural), ("Phase baseline (M1)", phase)):
        lines.append(
            f"| {name} | {_fmt(metrics['coverage_50'])} | {_fmt(metrics['coverage_80'])} "
            f"| {_fmt(metrics['coverage_95'])} | {_fmt(metrics['mean_interval_80_width'], 1)} "
            f"| {_fmt(metrics['total_bias_mean_sim_minus_actual'], 2)} "
            f"| {_fmt(metrics['chase_win_log_loss'])} | {_fmt(metrics['chase_win_brier'])} |"
        )
    lines += [
        "",
        f"Neural 80% coverage is {_fmt(coverage)} "
        f"(95% Wilson interval [{_fmt(ci_low)}, {_fmt(ci_high)}] over "
        f"{neural['n_innings']} innings; binomial noise alone is about "
        "+/-0.08 at two standard errors). "
        + (
            "**Gate passed:** coverage is within sampling noise of the nominal 80%."
            if gate_passed
            else "**Gate not met:** coverage is materially away from the nominal "
            "80% even allowing for sampling noise; see interpretation."
        ),
        "",
        f"- Coverage by innings: first innings "
        f"{_fmt(neural['coverage_80_innings_1'])} (bias "
        f"{_fmt(neural['bias_innings_1'], 2)} runs), chases "
        f"{_fmt(neural['coverage_80_innings_2'])} (bias "
        f"{_fmt(neural['bias_innings_2'], 2)} runs). Mean simulated innings-total "
        f"SD {_fmt(neural['mean_sim_sd_runs'], 1)} runs; MAE of the simulated "
        f"mean vs actual {_fmt(neural['total_mae_of_sim_mean'], 1)} runs.",
        f"- Chases ({neural['n_chases']}): mean predicted win probability at "
        f"innings start {_fmt(neural['chase_mean_p_win'])} vs actual win rate "
        f"{_fmt(neural['chase_actual_win_rate'])}.",
        f"- Batter runs: 80% interval coverage {_fmt(neural['batter_coverage_80'])} "
        f"over {neural['batter_n']} actual batter-innings (bias "
        f"{_fmt(neural['batter_bias_mean_sim_minus_actual'], 2)} runs). This is "
        "unconditional from innings start, while actual batters are selected "
        "by having got in, so it is a diagnostic rather than a pure "
        "calibration measure.",
        "- The phase baseline is era-naive (distributions pooled over all "
        "pre-2025 seasons, including low-scoring early IPL), so its large "
        "negative bias and under-coverage mostly measure scoring-environment "
        "drift; it is a contrast, not a calibrated simulator.",
        f"- Bowler wickets: 80% interval coverage "
        f"{_fmt(neural['bowler_wickets_coverage_80'])} over {neural['bowler_n']} "
        f"actual bowler-innings (bias "
        f"{_fmt(neural['bowler_wickets_bias_mean_sim_minus_actual'], 3)} wickets). "
        "Discrete low-count intervals are naturally conservative.",
        "",
        "## Performance",
        "",
        f"Full-innings simulation of {outcome['timing_sims']} sims of one "
        "innings on this machine: "
        + ", ".join(f"{name} {_fmt(seconds, 1)}s" for name, seconds in timings.items())
        + f". Replay runtimes: neural {_fmt(outcome['neural']['runtime_seconds'], 0)}s, "
        f"phase {_fmt(outcome['phase']['runtime_seconds'], 0)}s for "
        f"{outcome['n_eligible_innings']} innings x {outcome['sims_per_innings']} sims, "
        "batched across innings.",
        "",
        "## Limitations",
        "",
        "- Oracle bowling allocation in replay (actual bowler per over) removes "
        "captaincy uncertainty; coverage with a policy-chosen attack would be "
        "wider. Batting-order tail completion from the squad list is similarly "
        "approximate where batters did not bat.",
        "- One validation season (142 innings) gives wide coverage uncertainty; "
        "the Wilson interval above is the honest error bar. Rolling-origin "
        "replay by season is still to come.",
        "- Detailed events are sampled from the class-conditional historical "
        "distribution, independent of match state beyond the predicted class; "
        "the conditional-head model should sharpen this.",
        "- Pre-match form stays fixed during a simulated match (Milestone 2 "
        "snapshot design); current-match state updates ball by ball.",
        "- Retired hurt, Impact Player substitutions, super overs and "
        "rain-shortened allocations are not modelled.",
        "",
    ]
    return "\n".join(lines)


def simulate_match_from_parquet(
    match_id: str,
    innings_number: int = 1,
    predictor_name: str = "phase",
    n_sims: int = 10_000,
    seed: int = 42,
    data_dir: str | Path = "data/processed",
    threads: int = 2,
) -> dict[str, Any]:
    """Demo entry point: simulate one historical innings from its start."""
    matches, deliveries, features = load_tables(data_dir)
    match_rows = matches.filter(pl.col("match_id") == match_id)
    if match_rows.height == 0:
        raise ValueError(f"Match {match_id} not found in seasons up to 2025")
    season_year = int(str(match_rows["season"][0])[:4])
    replay = build_replay_innings(matches, deliveries, season_year=season_year, eligible_only=False)
    selected = [
        innings
        for innings in replay
        if innings.context.match_id == match_id and innings.context.innings_number == innings_number
    ]
    if not selected:
        raise ValueError(f"Innings {innings_number} of match {match_id} not found")
    innings = selected[0]
    # Pre-2025 calendar cutoff: straddle seasons (BBL 2024/25) must not
    # leak January 2025 validation deliveries into the event table.
    event_table = EventTable.from_deliveries(deliveries, max_match_date=date(2025, 1, 1))
    if predictor_name == "phase":
        predictor: Any = PhaseBaselinePredictor.from_features(features)
    elif predictor_name == "logistic":
        predictor = LogisticPredictor.from_artifacts()
    elif predictor_name == "neural":
        predictor = NeuralEnsemblePredictor.from_artifacts(
            Path(data_dir) / "features.parquet", threads=threads
        )
    else:
        raise ValueError(f"Unknown predictor: {predictor_name}")
    result = simulate([innings.context], predictor, event_table, n_sims=n_sims, seed=seed)
    from cricket_predictor.simulator.engine import innings_summary

    summary = innings_summary(result, 0)
    summary["match_id"] = match_id
    summary["innings_number"] = innings_number
    summary["predictor"] = predictor_name
    summary["actual_runs"] = innings.actual_runs
    summary["actual_wickets"] = innings.actual_wickets
    return summary
