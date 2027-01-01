"""Next-ball predictors for the simulator (Milestone 5).

All predictors implement the same protocol: given the vectorised
simulation state and the active row indices, return ``(n_active, 10)``
probabilities in ``OUTCOME_CLASSES`` order.

- :class:`PhaseBaselinePredictor` — Milestone 3 M1 phase distributions,
  no feature assembly, no torch.
- :class:`LogisticPredictor` — Milestone 3 M2 logistic regression from
  its pickle artifact.
- :class:`NeuralEnsemblePredictor` — Milestone 4 production candidate:
  3-seed temperature-scaled ensemble loaded from checkpoints. The
  checkpoints store weights only, so the feature encoder and entity
  vocabularies are refit deterministically on the pre-2025 training rows
  exactly as in training (verified against the artifact's tabular width).

Model predictors share :class:`FeatureAssembler`, which rebuilds the
Milestone 2/12 features for a batch of simulated states: match-state and
current-match columns from the simulated state, career/form/matchup/
venue/team columns from the context's prior-match snapshot bundle. The
assembler is validated against ``features.parquet`` by replaying real
innings through the state machine (see ``simulator.replay``).
"""

from __future__ import annotations

import json
import pickle
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from cricket_predictor.competitions import ALL_PHASES, phase_for_over
from cricket_predictor.enrichment.weather import (
    ODI_MATCH_WEATHER_COLUMNS,
    TEST_WEATHER_FEATURE_COLUMNS,
)
from cricket_predictor.evaluation.metrics import OUTCOME_CLASSES, align_probabilities
from cricket_predictor.features.build import (
    FEATURE_COLUMNS,
    REM_DECAY,
    TEST_EXTRA_COLUMNS,
    _default_test_extra,
    batter_quality,
    bowler_quality,
)
from cricket_predictor.features.reference import age_features, venue_physics_features
from cricket_predictor.models.train import (
    MODEL_FEATURE_COLUMNS,
    OneHotFeatureEncoder,
    PhaseDistribution,
    split_train_validation,
)
from cricket_predictor.simulator.engine import InningsContext, SimulationState
from cricket_predictor.simulator.snapshots import (
    BATTER_SNAPSHOT_COLUMNS,
    BOWLER_SNAPSHOT_COLUMNS,
    MATCHUP_SNAPSHOT_COLUMNS,
    VENUE_TEAM_SNAPSHOT_COLUMNS,
)

_ENTITY_COLUMNS = (
    "striker_id",
    "bowler_id",
    "venue_id",
    "batting_team",
    "bowling_team",
    "competition",
)


def _snapshot_matrix(snapshots: list[dict[str, Any] | None], columns: list[str]) -> np.ndarray:
    matrix = np.full((len(snapshots), len(columns)), np.nan, dtype=np.float64)
    for i, snapshot in enumerate(snapshots):
        if snapshot is None:
            continue
        for j, column in enumerate(columns):
            value = snapshot.get(column)
            if value is not None:
                matrix[i, j] = float(value)
    return matrix


def _derived_test_extra(
    context: InningsContext,
    *,
    score: float,
    wickets: float,
    legal: float,
    match_legal_before: float,
    target: float | None,
) -> dict[str, Any]:
    """TEST_EXTRA_COLUMNS from context innings totals + current state.

    Mirrors features.build._test_context_features for a single state;
    the assembler-exactness replay test pins the two together.
    """
    from cricket_predictor.competitions import LEGAL_BALLS_PER_DAY, NEW_BALL_OVERS
    from cricket_predictor.features.build import follow_on_threshold

    scheduled_days = context.scheduled_days or 5
    budget = scheduled_days * LEGAL_BALLS_PER_DAY
    balls_remaining_est = max(budget - match_legal_before, 0)
    innings_number = context.innings_number
    totals = list(context.innings_totals)
    batting_prev = sum(e["runs"] for e in totals if e["team"] == context.batting_team)
    other_total = sum(e["runs"] for e in totals if e["team"] != context.batting_team)
    lead = batting_prev + score - other_total
    prev_innings_runs = totals[-1]["runs"] if totals else None
    follow_on_enforced = bool(
        innings_number == 3 and len(totals) >= 2 and totals[1]["team"] == context.batting_team
    )
    threshold = follow_on_threshold(scheduled_days)
    follow_on_margin = (
        (totals[0]["runs"] - threshold + 1) - score if innings_number == 2 and totals else None
    )
    target_4th = target if innings_number >= 4 else None
    if target_4th is None and innings_number >= 4:
        target_4th = other_total - batting_prev + 1
    runs_required_4th = max(target_4th - score, 0) if target_4th is not None else None
    required_rate_4th = (
        runs_required_4th / (balls_remaining_est / 6)
        if runs_required_4th is not None and balls_remaining_est > 0
        else None
    )
    wickets_in_hand = max(10 - wickets, 0) + (10 if innings_number <= 2 else 0)
    cycle_overs = int(legal // 6) % NEW_BALL_OVERS
    return {
        "test_scheduled_days": scheduled_days,
        "test_match_legal_balls_before": match_legal_before,
        "test_match_balls_remaining_est": balls_remaining_est,
        "test_day_proxy": min(int(match_legal_before // LEGAL_BALLS_PER_DAY) + 1, scheduled_days),
        "test_session_proxy": int(match_legal_before % LEGAL_BALLS_PER_DAY)
        // (LEGAL_BALLS_PER_DAY // 3),
        "test_ball_age_overs": (legal % (NEW_BALL_OVERS * 6)) / 6,
        "test_overs_until_new_ball": (NEW_BALL_OVERS - cycle_overs) % NEW_BALL_OVERS,
        "test_innings_lead": lead,
        "test_prev_innings_runs": prev_innings_runs,
        "test_follow_on_enforced": follow_on_enforced,
        "test_follow_on_margin": follow_on_margin,
        "test_target_runs_4th": target_4th,
        "test_runs_required_4th": runs_required_4th,
        "test_required_rate_4th": required_rate_4th,
        "test_wickets_in_hand_match": wickets_in_hand,
        "test_draw_pressure": min(balls_remaining_est / max(wickets_in_hand * 54, 1), 3.0),
    }


def _fallback_prior_snapshots(match_format: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Neutral prior snapshot dicts for bundles without prior rows."""
    from cricket_predictor.features.build import _FALLBACK_PRIORS

    prior = _FALLBACK_PRIORS[match_format]
    batter = {
        "batter_career_runs_per_ball": prior["batter_runs_per_ball"],
        "batter_career_dismissal_rate": prior["batter_dismissal_rate"],
        "batter_career_four_rate": prior["batter_four_rate"],
        "batter_career_six_rate": prior["batter_six_rate"],
        "batter_form_100_balls": 0,
        "batter_form_100_runs_per_ball": None,
    }
    bowler = {
        "bowler_career_runs_conceded_per_legal_ball": prior["bowler_runs_conceded_per_legal_ball"],
        "bowler_career_wicket_rate_per_legal_ball": prior["bowler_wicket_rate"],
        "bowler_career_dot_rate": prior["bowler_dot_rate"],
        "bowler_career_four_rate": prior["bowler_four_rate"],
        "bowler_career_six_rate": prior["bowler_six_rate"],
        "bowler_career_wide_rate": prior["bowler_wide_rate"],
        "bowler_form_100_attempts": 0,
        "bowler_form_100_runs_conceded_per_attempt": None,
        "bowler_career_legal_balls": 0,
        "bowler_career_matches": 0,
    }
    return batter, bowler


class FeatureAssembler:
    """Rebuild Milestone 2 feature rows for simulated states, in batch."""

    def __init__(self) -> None:
        self.contexts: list[InningsContext] = []
        self._encoded_cache: dict[int, dict[str, Any]] = {}

    def prepare(self, contexts: list[InningsContext]) -> None:
        """Precompute per-context snapshot/id matrices for a batch."""
        self.contexts = contexts
        self._encoded_cache = {}
        max_batters = max(len(c.batting_order) for c in contexts)
        max_bowlers = max(len(c.bowling_pool) for c in contexts)
        self.max_batters = max_batters
        self.max_bowlers = max_bowlers
        n_contexts = len(contexts)
        self.batter_snap = np.full((n_contexts, max_batters, len(BATTER_SNAPSHOT_COLUMNS)), np.nan)
        self.bowler_snap = np.full((n_contexts, max_bowlers, len(BOWLER_SNAPSHOT_COLUMNS)), np.nan)
        self.matchup_snap = np.full(
            (n_contexts, max_batters, max_bowlers, len(MATCHUP_SNAPSHOT_COLUMNS)), np.nan
        )
        self.venue_team_snap = np.full((n_contexts, len(VENUE_TEAM_SNAPSHOT_COLUMNS)), np.nan)
        self.striker_ids = np.empty((n_contexts, max_batters), dtype=object)
        self.bowler_ids = np.empty((n_contexts, max_bowlers), dtype=object)
        # Milestone 14 matrices (rem_* quality tuples, attr/age/venue).
        max_bat_xi = max(len(c.batting_xi or ()) for c in contexts)
        max_bowl_xi = max(len(c.bowling_xi or ()) for c in contexts)
        self.max_bat_xi = max(max_bat_xi, 1)
        self.max_bowl_xi = max(max_bowl_xi, 1)
        self.xi_batter_quality = np.zeros((n_contexts, self.max_bat_xi, 6))
        self.xi_batter_valid = np.zeros((n_contexts, self.max_bat_xi), dtype=bool)
        self.xi_batter_order_pos = np.full((n_contexts, self.max_bat_xi), -1, dtype=np.int64)
        self.xi_batter_appeared = np.zeros((n_contexts, self.max_bat_xi), dtype=bool)
        self.xi_batter_explicit = np.zeros(n_contexts, dtype=bool)
        self.xi_bowler_quality = np.zeros((n_contexts, self.max_bowl_xi, 8))
        self.xi_bowler_valid = np.zeros((n_contexts, self.max_bowl_xi), dtype=bool)
        self.xi_bowler_pool_idx = np.full((n_contexts, self.max_bowl_xi), -1, dtype=np.int64)
        self.xi_bowler_entry_legal = np.zeros((n_contexts, self.max_bowl_xi))
        self.pool_bowler_quality = np.zeros((n_contexts, max_bowlers, 8))
        self.prior_batter_quality = np.zeros((n_contexts, 6))
        self.prior_bowler_quality = np.zeros((n_contexts, 8))
        self.bat_xi_known = np.array([c.batting_xi_known for c in contexts], dtype=bool)
        self.bowl_xi_known = np.array([c.bowling_xi_known for c in contexts], dtype=bool)
        self.batter_hand = np.full((n_contexts, max_batters), "unknown", dtype=object)
        self.bowler_arm = np.full((n_contexts, max_bowlers), "unknown", dtype=object)
        self.bowler_type = np.full((n_contexts, max_bowlers), "unknown", dtype=object)
        self.bowler_subtype = np.full((n_contexts, max_bowlers), "unknown", dtype=object)
        self.batter_age = np.full((n_contexts, max_batters, 3), np.nan)
        self.bowler_age = np.full((n_contexts, max_bowlers, 3), np.nan)
        self.venue_physics: list[dict[str, Any]] = []
        for i, context in enumerate(contexts):
            if context.snapshot is None:
                raise ValueError(
                    "Model predictors require a prior-match snapshot bundle on "
                    "each context (see simulator.snapshots); the phase "
                    "baseline predictor does not."
                )
            bundle = context.snapshot
            missing_batters = [p for p in context.batting_order if p not in bundle.batter]
            missing_bowlers = [p for p in context.bowling_pool if p not in bundle.bowler]
            if missing_batters or missing_bowlers:
                raise ValueError(
                    f"Snapshot bundle missing players: batters={missing_batters} "
                    f"bowlers={missing_bowlers}"
                )
            self.batter_snap[i, : len(context.batting_order)] = _snapshot_matrix(
                [bundle.batter[p] for p in context.batting_order], BATTER_SNAPSHOT_COLUMNS
            )
            self.bowler_snap[i, : len(context.bowling_pool)] = _snapshot_matrix(
                [bundle.bowler[p] for p in context.bowling_pool], BOWLER_SNAPSHOT_COLUMNS
            )
            for batter_pos, batter_id in enumerate(context.batting_order):
                for bowler_idx, bowler_id in enumerate(context.bowling_pool):
                    snapshot = bundle.matchup.get((batter_id, bowler_id))
                    if snapshot is not None:
                        self.matchup_snap[i, batter_pos, bowler_idx] = _snapshot_matrix(
                            [snapshot], MATCHUP_SNAPSHOT_COLUMNS
                        )[0]
            self.venue_team_snap[i] = _snapshot_matrix(
                [bundle.venue_team], VENUE_TEAM_SNAPSHOT_COLUMNS
            )[0]
            self.striker_ids[i, : len(context.batting_order)] = context.batting_order
            self.bowler_ids[i, : len(context.bowling_pool)] = context.bowling_pool
            match_format = context.match_format or "T20"
            fallback_batter, fallback_bowler = _fallback_prior_snapshots(match_format)
            prior_batter_snap = bundle.prior_batter or fallback_batter
            prior_bowler_snap = bundle.prior_bowler or fallback_bowler
            cap = (
                2.5
                * float(prior_batter_snap["batter_career_runs_per_ball"])
                / max(float(prior_batter_snap["batter_career_dismissal_rate"]), 1e-9)
            )
            self.prior_batter_quality[i] = batter_quality(prior_batter_snap, cap)
            self.prior_bowler_quality[i] = bowler_quality(prior_bowler_snap, match_format)
            order_pos = {pid: pos for pos, pid in enumerate(context.batting_order)}
            appeared = set(context.appeared_batter_ids or ())
            self.xi_batter_explicit[i] = context.appeared_batter_ids is not None
            for j, pid in enumerate(context.batting_xi or ()):
                snapshot = bundle.batter.get(pid) or prior_batter_snap
                self.xi_batter_quality[i, j] = batter_quality(snapshot, cap)
                self.xi_batter_valid[i, j] = True
                self.xi_batter_order_pos[i, j] = order_pos.get(pid, -1)
                self.xi_batter_appeared[i, j] = pid in appeared
            pool_idx = {pid: pos for pos, pid in enumerate(context.bowling_pool)}
            entry_legal = dict(context.bowler_legal_balls_xi)
            bowling_xi = context.bowling_xi or ()
            if bowling_xi:
                for j, pid in enumerate(bowling_xi):
                    snapshot = bundle.bowler.get(pid) or prior_bowler_snap
                    self.xi_bowler_quality[i, j] = bowler_quality(snapshot, match_format)
                    self.xi_bowler_valid[i, j] = True
                    self.xi_bowler_pool_idx[i, j] = pool_idx.get(pid, -1)
                    self.xi_bowler_entry_legal[i, j] = entry_legal.get(pid, 0)
            else:
                # No XI estimate: synthetic unknown attack (builder parity).
                width = min(11, self.max_bowl_xi)
                self.xi_bowler_quality[i, :width] = self.prior_bowler_quality[i]
                self.xi_bowler_valid[i, :width] = True
            for j, pid in enumerate(context.bowling_pool):
                self.pool_bowler_quality[i, j] = bowler_quality(bundle.bowler[pid], match_format)
            match_date = None
            if context.match_date:
                try:
                    match_date = date.fromisoformat(str(context.match_date)[:10])
                except ValueError:
                    match_date = None
            attributes = bundle.player_attributes
            for j, pid in enumerate(context.batting_order):
                entry = attributes.get(pid) or {}
                self.batter_hand[i, j] = entry.get("batting_hand") or "unknown"
                age = age_features("batter", pid, match_date, attributes)
                self.batter_age[i, j] = [
                    age["age_batter_years"] if age["age_batter_years"] is not None else np.nan,
                    age["age_batter_years_sq"]
                    if age["age_batter_years_sq"] is not None
                    else np.nan,
                    age["age_batter_known"],
                ]
            for j, pid in enumerate(context.bowling_pool):
                entry = attributes.get(pid) or {}
                self.bowler_arm[i, j] = entry.get("bowling_arm") or "unknown"
                self.bowler_type[i, j] = entry.get("bowling_type") or "unknown"
                self.bowler_subtype[i, j] = entry.get("bowling_subtype") or "unknown"
                age = age_features("bowler", pid, match_date, attributes)
                self.bowler_age[i, j] = [
                    age["age_bowler_years"] if age["age_bowler_years"] is not None else np.nan,
                    age["age_bowler_years_sq"]
                    if age["age_bowler_years_sq"] is not None
                    else np.nan,
                    age["age_bowler_known"],
                ]
            if bundle.venue_physics:
                self.venue_physics.append(bundle.venue_physics)
            else:
                self.venue_physics.append(venue_physics_features(context.venue_id))
        self.season = np.array([c.season_start_year for c in contexts], dtype=np.float64)
        self.innings_number = np.array([c.innings_number for c in contexts], dtype=np.float64)
        self.target = np.array(
            [c.target_runs if c.target_runs is not None else np.nan for c in contexts],
            dtype=np.float64,
        )
        self.total_balls = np.array([c.total_legal_balls for c in contexts], dtype=np.float64)
        self.scheduled_overs = np.array(
            [
                0 if (c.match_format or "T20") == "TEST" else (c.overs_per_innings or 20)
                for c in contexts
            ],
            dtype=np.float64,
        )
        self.max_bowler_balls = np.array(
            [c.max_bowler_overs * 6 for c in contexts], dtype=np.float64
        )
        self.formats = [c.match_format or "T20" for c in contexts]
        self.won_toss = np.array([c.batting_team_won_toss for c in contexts], dtype=bool)
        # Milestone 14 ODI weather matrix (contexts x 18, NaN-filled).
        # Only ODI contexts carry weather; other formats stay NaN so
        # their encoders (which never select these columns) are
        # unaffected, and wx_available resolves by format in assemble.
        self.odi_weather = np.full(
            (n_contexts, len(ODI_MATCH_WEATHER_COLUMNS)), np.nan, dtype=np.float64
        )
        for i, context in enumerate(contexts):
            if (context.match_format or "T20") != "ODI" or not context.weather:
                continue
            for j, column in enumerate(ODI_MATCH_WEATHER_COLUMNS):
                value = context.weather.get(column)
                if value is not None:
                    self.odi_weather[i, j] = float(value)
            if "wx_available" not in context.weather:
                self.odi_weather[i, 0] = 1.0

    def assemble(self, state: SimulationState, active_idx: np.ndarray) -> dict[str, np.ndarray]:
        """Feature columns (plus entity IDs) for the active simulations."""
        if not self.contexts:
            self.prepare(state.contexts)
        rows = active_idx
        ctx = state.context_idx[rows]
        striker = state.striker_pos[rows].astype(np.int64)
        non_striker = state.non_striker_pos[rows].astype(np.int64)
        bowler = state.bowler_idx[rows].astype(np.int64)
        legal = state.legal_balls[rows].astype(np.float64)
        score = state.score[rows].astype(np.float64)
        wickets = state.wickets[rows].astype(np.float64)
        over = (legal // 6).astype(np.int64)
        total_balls = self.total_balls[ctx]
        formats = [self.formats[i] for i in ctx]
        is_test = np.array([fmt == "TEST" for fmt in formats])
        test_rows = getattr(state, "test_rows", None)
        if test_rows is not None and "test_match_legal_balls_before" in test_rows:
            match_legal_before = test_rows["test_match_legal_balls_before"][rows].astype(np.float64)
        else:
            match_legal_before = (
                np.array(
                    [self.contexts[i].match_legal_balls_before_innings for i in ctx],
                    dtype=np.float64,
                )
                + legal
            )
        legal_remaining = np.where(
            is_test,
            np.maximum(total_balls - match_legal_before, 0),
            np.maximum(total_balls - legal, 0),
        )
        target = self.target[ctx]
        override = getattr(state, "target_override", None)
        if override is not None:
            row_target = override[rows]
            target = np.where(np.isnan(row_target), target, row_target)
        if test_rows is not None and "test_target_runs_4th" in test_rows:
            row_target = test_rows["test_target_runs_4th"][rows].astype(np.float64)
            target = np.where(is_test & ~np.isnan(row_target), row_target, target)
        is_chase = ~np.isnan(target)
        runs_required = np.where(is_chase, np.maximum(target - score, 0), np.nan)

        batter_fig = state.batter_fig[rows, striker].astype(np.float64)
        non_striker_fig = state.batter_fig[rows, non_striker].astype(np.float64)
        bowler_fig = state.bowler_fig[rows, bowler].astype(np.float64)
        batter_prev6 = state.batter_prev6[rows, striker].astype(np.float64)
        batter_prev12 = state.batter_prev12[rows, striker].astype(np.float64)
        bowler_prev6 = state.bowler_prev6[rows, bowler].astype(np.float64)
        bowler_prev12 = state.bowler_prev12[rows, bowler].astype(np.float64)
        overs_since = state.bowler_overs_since[rows, bowler].astype(np.float64)
        overs_since = np.where(overs_since < 0, np.nan, overs_since)
        batter_balls = batter_fig[:, 0]

        features: dict[str, np.ndarray] = {
            "competition": np.array([self.contexts[i].competition for i in ctx], dtype=object),
            "season_start_year": self.season[ctx],
            "rules_version": np.array([self.contexts[i].rules_version for i in ctx], dtype=object),
            "is_super_over": np.zeros(len(rows), dtype=bool),
            "innings_number": self.innings_number[ctx],
            "over_number": over + 1,
            "ball_in_over": legal % 6 + 1,
            "phase": np.array(
                [phase_for_over(self.formats[i], int(o)) for i, o in zip(ctx, over, strict=True)],
                dtype=object,
            ),
            "batting_team": np.array(
                [f"{self.contexts[i].competition}:{self.contexts[i].batting_team}" for i in ctx],
                dtype=object,
            ),
            "bowling_team": np.array(
                [f"{self.contexts[i].competition}:{self.contexts[i].bowling_team}" for i in ctx],
                dtype=object,
            ),
            "toss_decision": np.array([self.contexts[i].toss_decision for i in ctx], dtype=object),
            "batting_team_won_toss": self.won_toss[ctx],
            "score_before": score,
            "wickets_before": wickets,
            "wickets_remaining": np.maximum(10 - wickets, 0),
            "legal_balls_before": legal,
            "legal_balls_remaining": legal_remaining,
            "current_run_rate": np.where(legal > 0, score / np.maximum(legal, 1) * 6, np.nan),
            "is_chase": is_chase,
            "target_runs": target,
            "runs_required": runs_required,
            "required_run_rate": np.where(
                is_chase & (legal_remaining > 0),
                runs_required / np.maximum(legal_remaining, 1) * 6,
                np.nan,
            ),
            "overs_per_innings": self.scheduled_overs[ctx],
            "innings_total_legal_balls": total_balls,
            "legal_balls_remaining_fraction": np.where(
                total_balls > 0, legal_remaining / np.maximum(total_balls, 1), 0.0
            ),
            "is_shortened_innings": (~is_test) & (total_balls < self.scheduled_overs[ctx] * 6),
            "estimated_ball_age_overs": np.where(
                is_test,
                (legal % 480) / 6.0,
                legal
                / np.array(
                    [
                        12.0
                        if self.formats[i] == "ODI" and self.contexts[i].season_start_year >= 2011
                        else 6.0
                        for i in ctx
                    ]
                ),
            ),
            # Multi-day bowler allowance is unlimited; the feature is the
            # constant 0 exactly as in training.
            "bowler_balls_remaining_allowance": np.where(
                is_test,
                0.0,
                np.maximum(self.max_bowler_balls[ctx] - bowler_fig[:, 1], 0),
            ),
            "wickets_balls_resource": np.maximum(10 - wickets, 0) * legal_remaining,
            "batter_batting_position": striker + 1,
            "batter_balls_faced_innings": batter_balls,
            "batter_runs_innings": batter_fig[:, 1],
            "batter_fours_innings": batter_fig[:, 2],
            "batter_sixes_innings": batter_fig[:, 3],
            "batter_dots_innings": batter_fig[:, 4],
            "batter_runs_per_ball_innings": np.where(
                batter_balls > 0, batter_fig[:, 1] / np.maximum(batter_balls, 1), np.nan
            ),
            "batter_prev6_balls": np.minimum(batter_balls, 6),
            "batter_prev6_runs": batter_prev6[:, 0],
            "batter_prev6_boundaries": batter_prev6[:, 1],
            "batter_prev6_dots": batter_prev6[:, 2],
            "batter_prev12_balls": np.minimum(batter_balls, 12),
            "batter_prev12_runs": batter_prev12[:, 0],
            "batter_prev12_boundaries": batter_prev12[:, 1],
            "batter_prev12_dots": batter_prev12[:, 2],
            "non_striker_batting_position": non_striker + 1,
            "non_striker_balls_faced_innings": non_striker_fig[:, 0],
            "non_striker_runs_innings": non_striker_fig[:, 1],
            "partnership_runs": state.partnership_runs[rows].astype(np.float64),
            "partnership_balls": state.partnership_balls[rows].astype(np.float64),
            "bowler_attempts_match": bowler_fig[:, 0],
            "bowler_legal_balls_match": bowler_fig[:, 1],
            "bowler_overs_bowled_match": bowler_fig[:, 1] / 6,
            "bowler_runs_conceded_match": bowler_fig[:, 2],
            "bowler_wickets_match": bowler_fig[:, 3],
            "bowler_dots_match": bowler_fig[:, 4],
            "bowler_fours_conceded_match": bowler_fig[:, 5],
            "bowler_sixes_conceded_match": bowler_fig[:, 6],
            "bowler_wides_match": bowler_fig[:, 7],
            "bowler_no_balls_match": bowler_fig[:, 8],
            "bowler_legal_balls_current_spell": state.bowler_spell_legal[rows, bowler].astype(
                np.float64
            ),
            "bowler_overs_since_last_bowled": overs_since,
            "bowler_prev6_attempts": np.minimum(bowler_fig[:, 0], 6),
            "bowler_prev6_runs_conceded": bowler_prev6[:, 0],
            "bowler_prev6_wickets": bowler_prev6[:, 1],
            "bowler_prev6_dots": bowler_prev6[:, 2],
            "bowler_prev12_attempts": np.minimum(bowler_fig[:, 0], 12),
            "bowler_prev12_runs_conceded": bowler_prev12[:, 0],
            "bowler_prev12_wickets": bowler_prev12[:, 1],
            "bowler_prev12_dots": bowler_prev12[:, 2],
        }
        # Multi-day context columns: per-row values from the Test
        # simulator when present, else context-derived (single-state
        # next-ball / innings entry), else neutral defaults.
        defaults = _default_test_extra()
        for column in TEST_EXTRA_COLUMNS:
            if test_rows is not None and column in test_rows:
                features[column] = test_rows[column][rows].astype(np.float64)
            elif is_test.any():
                values = np.full(len(rows), np.nan, dtype=np.float64)
                for j, context_index in enumerate(ctx):
                    if not is_test[j]:
                        default = defaults[column]
                        values[j] = float(default or 0) if default is not None else np.nan
                        continue
                    context = self.contexts[context_index]
                    derived = _derived_test_extra(
                        context,
                        score=float(score[j]),
                        wickets=float(wickets[j]),
                        legal=float(legal[j]),
                        match_legal_before=float(match_legal_before[j]),
                        target=float(target[j]) if not np.isnan(target[j]) else None,
                    )
                    value = derived[column]
                    values[j] = np.nan if value is None else float(value)
                features[column] = values
            else:
                value = defaults[column]
                features[column] = np.full(
                    len(rows), np.nan if value is None else float(value), dtype=np.float64
                )
        for column in TEST_WEATHER_FEATURE_COLUMNS:
            if test_rows is not None and column in test_rows:
                features[column] = test_rows[column][rows].astype(np.float64)
            else:
                # No weather input at serving unless supplied per row;
                # the encoder imputes train medians (wx_available=0).
                features[column] = np.full(
                    len(rows), 0.0 if column == "wx_available" else np.nan, dtype=np.float64
                )
        # Milestone 14 ODI weather columns. wx_available is shared with
        # the Test spec: ODI rows take the ODI value (1.0 only with
        # supplied weather, else 0.0 + median imputation), Test rows
        # keep the per-day value set above, T20 rows stay 0.0.
        is_odi = np.array([fmt == "ODI" for fmt in formats])
        odi_rows = self.odi_weather[ctx]
        for j, column in enumerate(ODI_MATCH_WEATHER_COLUMNS):
            if column == "wx_available":
                features[column] = np.where(
                    is_odi,
                    np.where(np.isnan(odi_rows[:, j]), 0.0, odi_rows[:, j]),
                    features[column],
                )
            else:
                features[column] = np.where(is_odi, odi_rows[:, j], np.nan)
        second_innings = (self.innings_number[ctx] >= 2).astype(np.float64)
        humidity_morning = features["wx_humidity_morning_pct"]
        dew_spread_morning = features["wx_dew_spread_morning_c"]
        features["wx_humidity_x_innings2"] = np.where(
            is_odi, humidity_morning * second_innings, np.nan
        )
        features["wx_dew_spread_x_innings2"] = np.where(
            is_odi, dew_spread_morning * second_innings, np.nan
        )
        batter_snapshot = self.batter_snap[ctx, striker]
        for j, column in enumerate(BATTER_SNAPSHOT_COLUMNS):
            features[column] = batter_snapshot[:, j]
        bowler_snapshot = self.bowler_snap[ctx, bowler]
        for j, column in enumerate(BOWLER_SNAPSHOT_COLUMNS):
            features[column] = bowler_snapshot[:, j]
        matchup_snapshot = self.matchup_snap[ctx, striker, bowler]
        for j, column in enumerate(MATCHUP_SNAPSHOT_COLUMNS):
            features[column] = matchup_snapshot[:, j]
        venue_team_snapshot = self.venue_team_snap[ctx]
        for j, column in enumerate(VENUE_TEAM_SNAPSHOT_COLUMNS):
            features[column] = venue_team_snapshot[:, j]
        features.update(
            self._m14_features(
                state,
                rows,
                ctx,
                striker,
                non_striker,
                bowler,
                legal,
                wickets,
                legal_remaining,
                is_test,
            )
        )
        features["striker_id"] = self.striker_ids[ctx, striker]
        features["non_striker_id"] = self.striker_ids[ctx, non_striker]
        features["bowler_id"] = self.bowler_ids[ctx, bowler]
        features["venue_id"] = np.array([self.contexts[i].venue_id for i in ctx], dtype=object)
        return features

    def _m14_features(
        self,
        state: SimulationState,
        rows: np.ndarray,
        ctx: np.ndarray,
        striker: np.ndarray,
        non_striker: np.ndarray,
        bowler: np.ndarray,
        legal: np.ndarray,
        wickets: np.ndarray,
        legal_remaining: np.ndarray,
        is_test: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Milestone 14 columns, mirroring features.build formulas."""
        n = len(rows)
        features: dict[str, np.ndarray] = {}
        # --- remaining batting ---
        quality = self.xi_batter_quality[ctx]  # (n, X, 6)
        valid = self.xi_batter_valid[ctx]
        next_pos = state.next_batter_pos[rows].astype(np.int64)
        order_pos = self.xi_batter_order_pos[ctx]
        derived_appeared = (order_pos >= 0) & (order_pos < next_pos[:, None])
        explicit = self.xi_batter_explicit[ctx]
        appeared = np.where(explicit[:, None], self.xi_batter_appeared[ctx], derived_appeared)
        unappeared = valid & ~appeared
        rank = np.cumsum(unappeared, axis=1) - 1
        slots = np.maximum(10 - wickets - 1, 0)
        included = unappeared & (rank < slots[:, None])
        weights = np.where(included, REM_DECAY ** np.maximum(rank, 0), 0.0)
        weight_sum = weights.sum(axis=1)
        prior_bat = self.prior_batter_quality[ctx]
        has_tail = included.any(axis=1)
        count = included.sum(axis=1).astype(np.float64)
        # Empty XI (no estimate): synthetic unknown fillers, count=slots.
        empty_xi = ~valid.any(axis=1)
        count = np.where(empty_xi, slots, count)
        next_quality = np.where(
            has_tail[:, None],
            quality[np.arange(n), np.argmax(included, axis=1)],
            prior_bat,
        )

        def wmean(index: int) -> np.ndarray:
            total = (weights * quality[:, :, index]).sum(axis=1)
            return np.where(
                weight_sum > 0, total / np.maximum(weight_sum, 1e-12), prior_bat[:, index]
            )

        features["rem_bat_count"] = count
        features["rem_bat_next_runs_per_ball"] = next_quality[:, 0]
        features["rem_bat_next_dismissal_rate"] = next_quality[:, 1]
        features["rem_bat_mean_runs_per_ball"] = wmean(0)
        features["rem_bat_mean_dismissal_rate"] = wmean(1)
        features["rem_bat_boundary_rate"] = wmean(2)
        features["rem_bat_expected_runs"] = np.where(
            empty_xi,
            slots * prior_bat[:, 5],
            (included * quality[:, :, 5]).sum(axis=1),
        )
        features["rem_bat_form100_delta"] = np.where(
            weight_sum > 0,
            (weights * quality[:, :, 3]).sum(axis=1) / np.maximum(weight_sum, 1e-12),
            0.0,
        )
        features["rem_bat_form100_coverage"] = np.where(
            weight_sum > 0,
            (weights * quality[:, :, 4]).sum(axis=1) / np.maximum(weight_sum, 1e-12),
            0.0,
        )
        # --- remaining bowling (expected allocation) ---
        bowl_quality = self.xi_bowler_quality[ctx]  # (n, X, 8)
        bowl_valid = self.xi_bowler_valid[ctx]
        pool_idx = self.xi_bowler_pool_idx[ctx]
        bowler_fig = state.bowler_fig[rows].astype(np.float64)  # (n, pool, fields)
        pool_legal = bowler_fig[:, :, 1]
        gathered = np.take_along_axis(pool_legal, np.maximum(pool_idx, 0), axis=1)
        bowled_xi = np.where(pool_idx >= 0, gathered, self.xi_bowler_entry_legal[ctx])
        # Extra slot for a current bowler outside the XI (forced only).
        current_in_xi = (pool_idx == bowler[:, None]).any(axis=1) & (bowler >= 0)
        extra_quality = self.pool_bowler_quality[ctx, np.maximum(bowler, 0)]
        extra_bowled = pool_legal[np.arange(n), np.maximum(bowler, 0)]
        quality_all = np.concatenate([bowl_quality, extra_quality[:, None, :]], axis=1)
        bowled_all = np.concatenate([bowled_xi, extra_bowled[:, None]], axis=1)
        valid_all = np.concatenate([bowl_valid, (~current_in_xi & (bowler >= 0))[:, None]], axis=1)
        horizon = np.where(is_test, np.minimum(legal_remaining, 180.0), legal_remaining)
        usage = quality_all[:, :, 7]
        weights_b = np.where(
            valid_all,
            usage * np.where(is_test[:, None], np.exp(-bowled_all / 300.0), 1.0),
            0.0,
        )
        weights_b[:, -1] = 0.0  # extra slot never gets expected share
        caps = np.where(
            is_test[:, None],
            np.inf,
            np.maximum(self.max_bowler_balls[ctx][:, None] - bowled_all, 0.0),
        )
        caps = np.where(valid_all, caps, 0.0)
        # Forced mid-over balls to the current bowler.
        allocation = np.zeros_like(weights_b)
        in_over = (legal % 6).astype(np.int64)
        forced = np.where(
            (in_over > 0) & (bowler >= 0),
            np.minimum(6 - in_over, horizon),
            0.0,
        )
        current_slot = np.where(
            current_in_xi,
            np.argmax(pool_idx == bowler[:, None], axis=1),
            quality_all.shape[1] - 1,
        )
        allocation[np.arange(n), current_slot] = forced
        caps[np.arange(n), current_slot] = np.maximum(
            caps[np.arange(n), current_slot] - forced, 0.0
        )
        # Vectorised water-filling (mirrors build._waterfill). caps
        # already net of forced balls; cap_left tracks the rest.
        remaining = np.minimum(horizon - forced, caps.sum(axis=1))
        remaining = np.maximum(remaining, 0.0)
        cap_left = caps.copy()
        active = valid_all & (caps > 0) & (weights_b > 0)
        for _ in range(quality_all.shape[1] + 1):
            weight_sum_b = np.where(active, weights_b, 0.0).sum(axis=1)
            live = (remaining > 1e-12) & (weight_sum_b > 0)
            if not live.any():
                break
            share = np.where(
                active & live[:, None],
                remaining[:, None] * weights_b / np.maximum(weight_sum_b, 1e-12)[:, None],
                0.0,
            )
            capped = active & live[:, None] & (share >= cap_left)
            if not capped.any():
                allocation = allocation + share
                remaining = np.where(live, 0.0, remaining)
                break
            add = np.where(capped, cap_left, 0.0)
            allocation = allocation + add
            cap_left = cap_left - add
            remaining = remaining - add.sum(axis=1)
            active = active & ~capped
        shares = np.where(
            horizon[:, None] > 0, allocation / np.maximum(horizon, 1e-12)[:, None], 0.0
        )
        prior_bowl = self.prior_bowler_quality[ctx]
        has_alloc = (horizon > 0) & (shares.sum(axis=1) > 0)

        def smean(index: int) -> np.ndarray:
            total = (shares * quality_all[:, :, index]).sum(axis=1)
            return np.where(has_alloc, total, prior_bowl[:, index])

        features["rem_bowl_conceded_per_ball"] = smean(0)
        features["rem_bowl_wicket_rate"] = smean(1)
        features["rem_bowl_dot_rate"] = smean(2)
        features["rem_bowl_boundary_rate"] = smean(3)
        features["rem_bowl_wide_rate"] = smean(4)
        features["rem_bowl_form100_delta"] = np.where(
            has_alloc, (shares * quality_all[:, :, 5]).sum(axis=1), 0.0
        )
        features["rem_bowl_form100_coverage"] = np.where(
            has_alloc, (shares * quality_all[:, :, 6]).sum(axis=1), 0.0
        )
        fallback_effective = np.where(
            is_test, 4.5, np.where(np.array([self.formats[i] == "ODI" for i in ctx]), 5.5, 5.0)
        )
        features["rem_bowl_effective_bowlers"] = np.where(
            has_alloc, 1.0 / np.maximum((shares**2).sum(axis=1), 1e-12), fallback_effective
        )
        max_usage = np.where(valid_all, usage, 0.0).max(axis=1)
        features["rem_bowl_part_timer_share"] = np.where(
            has_alloc,
            (shares * (usage < 0.2 * max_usage[:, None])).sum(axis=1),
            0.0,
        )
        features["rem_bat_xi_known"] = self.bat_xi_known[ctx].astype(np.float64)
        features["rem_bowl_xi_known"] = self.bowl_xi_known[ctx].astype(np.float64)
        # --- venue physics ---
        venue_rows = [self.venue_physics[i] for i in ctx]
        features["venue_altitude_m"] = np.array(
            [
                row["venue_altitude_m"] if row["venue_altitude_m"] is not None else np.nan
                for row in venue_rows
            ],
            dtype=np.float64,
        )
        features["venue_altitude_sqrt"] = np.array(
            [row["venue_altitude_sqrt"] for row in venue_rows], dtype=np.float64
        )
        features["venue_altitude_known"] = np.array(
            [row["venue_altitude_known"] for row in venue_rows], dtype=np.float64
        )
        features["venue_coord_precision"] = np.array(
            [row["venue_coord_precision"] for row in venue_rows], dtype=object
        )
        # --- attributes + age ---
        batter_hand = self.batter_hand[ctx, striker]
        non_striker_hand = self.batter_hand[ctx, non_striker]
        bowler_arm = self.bowler_arm[ctx, np.maximum(bowler, 0)]
        bowler_type = self.bowler_type[ctx, np.maximum(bowler, 0)]
        bowler_subtype = self.bowler_subtype[ctx, np.maximum(bowler, 0)]
        features["attr_batter_batting_hand"] = batter_hand
        features["attr_non_striker_batting_hand"] = non_striker_hand
        features["attr_bowler_bowling_arm"] = bowler_arm
        features["attr_bowler_bowling_type"] = bowler_type
        features["attr_bowler_bowling_subtype"] = bowler_subtype
        same_hand = np.full(n, np.nan)
        known_pair = np.isin(batter_hand, ["L", "R"]) & np.isin(bowler_arm, ["L", "R"])
        same_hand[known_pair] = (batter_hand[known_pair] == bowler_arm[known_pair]).astype(float)
        features["attr_matchup_same_hand"] = same_hand
        pair = np.full(n, np.nan)
        known_lr = np.isin(batter_hand, ["L", "R"]) & np.isin(non_striker_hand, ["L", "R"])
        pair[known_lr] = (batter_hand[known_lr] != non_striker_hand[known_lr]).astype(float)
        features["attr_pair_left_right"] = pair
        hand_x_type = np.full(n, "unknown", dtype=object)
        for j in range(n):
            if batter_hand[j] in ("L", "R") and bowler_subtype[j] != "unknown":
                collapsed = bowler_subtype[j]
                if bowler_type[j] == "pace":
                    collapsed = "pace"
                elif collapsed in ("other", "fast", "medium_fast", "medium"):
                    collapsed = "other_spin" if bowler_type[j] == "spin" else "pace"
                hand_x_type[j] = f"{batter_hand[j]}_{collapsed}"
        features["attr_matchup_hand_x_type"] = hand_x_type
        batter_age = self.batter_age[ctx, striker]
        non_striker_age = self.batter_age[ctx, non_striker]
        bowler_age = self.bowler_age[ctx, np.maximum(bowler, 0)]
        for prefix, values in (
            ("batter", batter_age),
            ("non_striker", non_striker_age),
            ("bowler", bowler_age),
        ):
            features[f"age_{prefix}_years"] = values[:, 0]
            features[f"age_{prefix}_years_sq"] = values[:, 1]
            features[f"age_{prefix}_known"] = values[:, 2]
        return features

    def assemble_encoded(
        self, state: SimulationState, active_idx: np.ndarray, encoder: OneHotFeatureEncoder
    ) -> np.ndarray:
        """Encoded tabular matrix matching ``OneHotFeatureEncoder.transform``.

        Vectorised equivalent of the encoder: numeric median-impute +
        standardise, categorical one-hot with an ``__other__`` bucket.
        Context-constant categorical codes are precomputed per encoder.
        """
        features = self.assemble(state, active_idx)
        cache = self._encoded_cache.get(id(encoder))
        if cache is None:
            cache = self._build_encoded_cache(encoder)
            self._encoded_cache[id(encoder)] = cache
        n_rows = len(active_idx)
        matrix = np.zeros((n_rows, len(encoder.feature_names_)), dtype=np.float64)
        numeric_columns = encoder.numeric_columns
        numeric = np.column_stack(
            [np.asarray(features[column], dtype=np.float64) for column in numeric_columns]
        )
        numeric = np.where(np.isnan(numeric), cache["medians"], numeric)
        matrix[:, : len(numeric_columns)] = (numeric - cache["means"]) / cache["stds"]
        offset = len(numeric_columns)
        ctx = state.context_idx[active_idx]
        over = (state.legal_balls[active_idx] // 6).astype(np.int64)
        phase_index = np.array(
            [
                ALL_PHASES.index(phase_for_over(self.formats[i], int(o)))
                for i, o in zip(ctx, over, strict=True)
            ],
            dtype=np.int64,
        )
        for column in encoder.categorical_columns:
            width = len(encoder.categories_[column]) + 1
            if column == "phase":
                codes = cache["phase_codes"][phase_index]
            elif column.startswith("attr_") or column == "venue_coord_precision":
                # Per-row categoricals (player attributes / venue).
                categories = encoder.categories_[column]
                index = {category: i for i, category in enumerate(categories)}
                codes = np.array(
                    [index.get(str(value), len(categories)) for value in features[column]],
                    dtype=np.int64,
                )
            else:
                codes = cache["context_codes"][column][ctx]
            matrix[np.arange(n_rows), offset + codes] = 1.0
            offset += width
        return matrix

    def _build_encoded_cache(self, encoder: OneHotFeatureEncoder) -> dict[str, Any]:
        context_codes: dict[str, np.ndarray] = {}
        for column in encoder.categorical_columns:
            if column == "phase":
                continue
            categories = encoder.categories_[column]
            index = {category: i for i, category in enumerate(categories)}
            values = []
            for context in self.contexts:
                value = getattr(context, column, None)
                if column in ("batting_team", "bowling_team"):
                    qualified = f"{context.competition}:{value}"
                    # Pre-Milestone-8 encoders/vocabs use plain team names.
                    value = qualified if qualified in index else value
                values.append(index.get(str(value), len(categories)))
            context_codes[column] = np.array(values, dtype=np.int64)
        phase_categories = encoder.categories_.get("phase", [])
        phase_index = {category: i for i, category in enumerate(phase_categories)}
        return {
            "medians": np.array([encoder.medians_[c] for c in encoder.numeric_columns]),
            "means": np.array([encoder.means_[c] for c in encoder.numeric_columns]),
            "stds": np.array([encoder.stds_[c] for c in encoder.numeric_columns]),
            "context_codes": context_codes,
            "phase_codes": np.array(
                [phase_index.get(phase, len(phase_categories)) for phase in ALL_PHASES],
                dtype=np.int64,
            ),
        }


class PhaseBaselinePredictor:
    """Milestone 3 M1: outcome distribution by innings phase only."""

    def __init__(self, by_phase: dict[str, np.ndarray], global_distribution: np.ndarray) -> None:
        self.by_phase = by_phase
        self.global_distribution = global_distribution
        self._matrix = np.vstack([by_phase.get(phase, global_distribution) for phase in ALL_PHASES])

    @classmethod
    def from_features(
        cls, features: pl.DataFrame, max_season_start_year: int = 2024
    ) -> PhaseBaselinePredictor:
        if "match_date" in features.columns:
            train = features.filter(
                (pl.col("match_date").dt.year() <= max_season_start_year)
                & (~pl.col("is_super_over"))
            )
        else:
            train = features.filter(
                (pl.col("season_start_year") <= max_season_start_year) & (~pl.col("is_super_over"))
            )
        from cricket_predictor.evaluation.metrics import encode_outcomes

        model = PhaseDistribution().fit(
            train["phase"].to_list(), encode_outcomes(train["label_outcome_class"].to_list())
        )
        assert model.global_.probabilities_ is not None
        return cls(model.by_phase_, model.global_.probabilities_)

    def predict(self, state: SimulationState, active_idx: np.ndarray) -> np.ndarray:
        over = (state.legal_balls[active_idx] // 6).astype(np.int64)
        formats = [state.contexts[i].match_format or "T20" for i in state.context_idx[active_idx]]
        phase_index = np.array(
            [
                ALL_PHASES.index(phase_for_over(fmt, int(o)))
                for fmt, o in zip(formats, over, strict=True)
            ],
            dtype=np.int64,
        )
        return self._matrix[phase_index].copy()


class LogisticPredictor:
    """Milestone 3 M2 logistic regression as a simulator predictor."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self.assembler = FeatureAssembler()

    @classmethod
    def from_artifacts(
        cls, artifact_dir: str | Path = "artifacts/milestone-3"
    ) -> LogisticPredictor:
        path = Path(artifact_dir) / "models.pkl"
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} not found; run `cricket-predictor train-baselines` first"
            )
        with path.open("rb") as handle:
            models = pickle.load(handle)
        return cls(models["M2 logistic"])

    def prepare(self, contexts: list[InningsContext]) -> None:
        self.assembler.prepare(contexts)

    def predict(self, state: SimulationState, active_idx: np.ndarray) -> np.ndarray:
        matrix = self.assembler.assemble_encoded(state, active_idx, self.model.encoder)
        proba = self.model.classifier.predict_proba(matrix)
        classes = [OUTCOME_CLASSES[int(c)] for c in self.model.classifier.classes_]
        return align_probabilities(proba, classes)


class NeuralEnsemblePredictor:
    """Milestone 4 neural ensemble (production candidate) as a predictor."""

    def __init__(
        self,
        models: list[Any],
        temperatures: list[float],
        encoder: OneHotFeatureEncoder,
        vocabs: dict[str, dict],
        chunk_size: int = 4096,
    ) -> None:
        self.models = models
        self.temperatures = temperatures
        self.encoder = encoder
        self.vocabs = vocabs
        self.chunk_size = chunk_size
        self.assembler = FeatureAssembler()
        self._entity_codes: dict[str, np.ndarray] = {}

    @classmethod
    def from_artifacts(
        cls,
        features_path: str | Path = "data/processed/features.parquet",
        artifact_dir: str | Path = "artifacts/milestone-4",
        threads: int = 2,
        chunk_size: int = 4096,
    ) -> NeuralEnsemblePredictor:
        from cricket_predictor.models.neural import (
            ENTITY_COLUMNS,
            NEURAL_CONFIG,
            _build_model,
            _require_torch,
            build_vocab,
        )

        torch = _require_torch()
        if threads is not None:
            torch.set_num_threads(threads)
        artifacts = Path(artifact_dir)
        metrics_path = artifacts / "metrics.json"
        if not metrics_path.is_file():
            raise FileNotFoundError(
                f"{metrics_path} not found; run `cricket-predictor train-neural` first"
            )
        metrics = json.loads(metrics_path.read_text())
        # Refit encoder/vocabularies on the exact pre-2025 training rows,
        # as in training; 2026 rows are filtered in the lazy scan.
        frame = (
            pl.scan_parquet(features_path)
            .filter((pl.col("match_date") < pl.date(2026, 1, 1)) & (~pl.col("is_super_over")))
            .collect()
        )
        train, _validation = split_train_validation(frame)
        encoder = OneHotFeatureEncoder(MODEL_FEATURE_COLUMNS).fit(train)
        if len(encoder.feature_names_) != metrics["tabular_dim"]:
            raise ValueError(
                "Refit encoder width does not match the neural artifact "
                f"({len(encoder.feature_names_)} != {metrics['tabular_dim']}); "
                "features.parquet may have changed since training"
            )
        vocabs = {
            column: build_vocab(train[column].to_list())
            for column, _ in ENTITY_COLUMNS
            if column in metrics["vocab_sizes"]
        }
        vocab_sizes = {column: len(vocab) for column, vocab in vocabs.items()}
        if vocab_sizes != metrics["vocab_sizes"]:
            raise ValueError("Refit vocabularies do not match the neural artifact")
        config = {**NEURAL_CONFIG, **metrics["config"]}
        config["hidden_dims"] = tuple(config["hidden_dims"])
        models = []
        temperatures = []
        for run in metrics["variants"]["full"]["final_runs"]:
            seed = run["seed"]
            checkpoint = artifacts / f"full_seed{seed}.pt"
            if not checkpoint.is_file():
                raise FileNotFoundError(f"{checkpoint} not found")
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
        return cls(models, temperatures, encoder, vocabs, chunk_size=chunk_size)

    def prepare(self, contexts: list[InningsContext]) -> None:
        from cricket_predictor.models.neural import encode_ids

        self.assembler.prepare(contexts)
        max_batters = self.assembler.max_batters
        max_bowlers = self.assembler.max_bowlers
        striker_codes = np.zeros((len(contexts), max_batters), dtype=np.int64)
        bowler_codes = np.zeros((len(contexts), max_bowlers), dtype=np.int64)
        for i, context in enumerate(contexts):
            striker_codes[i, : len(context.batting_order)] = encode_ids(
                list(context.batting_order), self.vocabs["striker_id"]
            )
            bowler_codes[i, : len(context.bowling_pool)] = encode_ids(
                list(context.bowling_pool), self.vocabs["bowler_id"]
            )

        def team_values(attr: str) -> list[str]:
            vocab = self.vocabs[attr]
            values = []
            for context in contexts:
                plain = getattr(context, attr)
                qualified = f"{context.competition}:{plain}"
                values.append(qualified if qualified in vocab else plain)
            return values

        self._entity_codes = {
            "striker_id": striker_codes,
            "bowler_id": bowler_codes,
            "venue_id": encode_ids([c.venue_id for c in contexts], self.vocabs["venue_id"]),
            "batting_team": encode_ids(team_values("batting_team"), self.vocabs["batting_team"]),
            "bowling_team": encode_ids(team_values("bowling_team"), self.vocabs["bowling_team"]),
        }
        if "competition" in self.vocabs:
            self._entity_codes["competition"] = encode_ids(
                [c.competition for c in contexts], self.vocabs["competition"]
            )

    def predict(self, state: SimulationState, active_idx: np.ndarray) -> np.ndarray:
        from cricket_predictor.models.neural import _require_torch, apply_temperature

        torch = _require_torch()
        if not self._entity_codes:
            self.prepare(state.contexts)
        rows = active_idx
        ctx = state.context_idx[rows]
        striker = state.striker_pos[rows].astype(np.int64)
        bowler = state.bowler_idx[rows].astype(np.int64)
        tabular = self.assembler.assemble_encoded(state, rows, self.encoder).astype(np.float32)
        ids = {
            "striker_id": self._entity_codes["striker_id"][ctx, striker],
            "bowler_id": self._entity_codes["bowler_id"][ctx, bowler],
            "venue_id": self._entity_codes["venue_id"][ctx],
            "batting_team": self._entity_codes["batting_team"][ctx],
            "bowling_team": self._entity_codes["bowling_team"][ctx],
        }
        if "competition" in self._entity_codes:
            ids["competition"] = self._entity_codes["competition"][ctx]
        seq_numeric = np.zeros((len(rows), state.seq_numeric.shape[1], 8), dtype=np.float32)
        seq_numeric[:, :, 0:3] = state.seq_numeric[rows, :, 0:3]
        seq_numeric[:, :, 3] = state.seq_striker_pos[rows] == striker[:, None]
        seq_numeric[:, :, 4] = state.seq_bowler_idx[rows] == bowler[:, None]
        seq_numeric[:, :, 5:8] = state.seq_numeric[rows, :, 3:6]
        seq_outcome = state.seq_outcome[rows]
        seq_len = state.seq_len[rows].astype(np.int64)

        probabilities = np.zeros((len(rows), len(OUTCOME_CLASSES)), dtype=np.float64)
        with torch.inference_mode():
            for start in range(0, len(rows), self.chunk_size):
                stop = min(start + self.chunk_size, len(rows))
                args = (
                    torch.from_numpy(tabular[start:stop]),
                    {
                        column: torch.from_numpy(values[start:stop])
                        for column, values in ids.items()
                    },
                    torch.from_numpy(seq_outcome[start:stop]),
                    torch.from_numpy(seq_numeric[start:stop]),
                    torch.from_numpy(seq_len[start:stop]),
                )
                for model, temperature in zip(self.models, self.temperatures, strict=True):
                    logits = model(*args).numpy().astype(np.float64)
                    probabilities[start:stop] += apply_temperature(logits, temperature)
        return probabilities / len(self.models)


__all__ = [
    "FEATURE_COLUMNS",
    "FeatureAssembler",
    "LogisticPredictor",
    "NeuralEnsemblePredictor",
    "PhaseBaselinePredictor",
]
