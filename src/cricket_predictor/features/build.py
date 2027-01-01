"""Point-in-time feature construction (Milestone 2).

One output row per delivery attempt. Every feature is computable before the
delivery it describes:

* **Match / innings state** (score, wickets, current batter and bowler
  figures, partnership, recent balls today) updates ball by ball within a
  match, using only earlier deliveries of that match.
* **Career, recent-form, matchup, venue and team aggregates** are
  *prior-match only*: they are snapshotted as of the start of the match
  date and never include the current match. Matches played on the same
  date share one snapshot, so an earlier same-day match cannot leak into a
  later one either (the intra-day order is not known from the data).
  Shrinkage priors are global means over prior dates only; before any data
  exists a fixed neutral T20 prior (below) is used, so unseen players get
  the prior mean with zero exposure.
* Super-over deliveries get rows (flagged ``is_super_over``) but are
  excluded from career/form/venue/team aggregates, which describe normal
  innings play.
* Milestone 8 (pooled men's T20): player career/form/matchup aggregates are
  global across competitions (form carries across leagues and internationals),
  while venue and team priors are per competition context, and team identity
  is competition-qualified (``ipl:Mumbai Indians``) so names never collide
  across competitions. Same-date matches share one snapshot across
  competitions too.
* Milestone 12 (men's ODI/List A): the same pipeline at 50 overs. Phases
  are powerplay (1-10), consolidation (11-25), middle (26-40), death
  (41-50); era-dependent fielding restrictions ride on ``rules_version``
  (see ``competitions.rules_version_for``). Extra match-state features
  carry innings length, shortened-innings flag (chase target overs known
  at chase start; innings-1 rain shortening is not reliably known from
  Cricsheet and is never inferred from the outcome), balls-remaining
  fraction, wickets x balls resource, bowler allowance remaining
  (10-over cap) and an estimated ball-age proxy: with two new balls
  (ODI from 2011, all List A here) each ball ages at half the innings
  rate, so age ~= legal balls bowled / 12 overs; before two new balls
  (and in T20) age ~= overs bowled. ``outcome_method`` (D/L) is never a
  feature. Aggregates are built per format: an ODI build's priors never
  see T20 deliveries and vice versa.

Exposure semantics:

* A **ball faced** is any delivery attempt except a wide; a no-ball counts
  as a ball faced. Batter dismissal/dot/four/six rates use balls faced.
* A **legal ball bowled** excludes wides and no-balls. Bowler career rates
  (runs conceded, wickets, dots, fours, sixes) are per legal ball, with
  runs conceded including wide/no-ball penalty runs but excluding byes,
  leg-byes and penalty runs. Wide/no-ball rates are per delivery attempt.
* Bowler recent form is over delivery *attempts* (the unit being
  predicted, extras included); batter recent form is over balls faced.
* A batter dot is a ball faced with no batter runs and no dismissal; a
  bowler dot is a legal ball with no runs scored. A bowler wicket excludes
  run outs, retired hurt/out and obstructing the field.

Milestone 14 families (appended after TEST_EXTRA_COLUMNS, one schema
for all formats): ``rem_*`` remaining-resource strength (yet-to-bat XI
quality + expected bowling allocation; XI truncated to first 11 listed
so substitute identity cannot leak, with deterministic match-team XI
masking at p=0.10 replaced by the last-seen XI so the estimated-XI
serving path is trained, flagged by ``rem_*_xi_known``), ``exp_*``
experience/workload (prior-match only, windows anchored on the previous
match's end date), ``venue_*`` altitude physics and ``attr_*``/``age_*``
player attributes (static reference tables, see features.reference;
unknown is explicit). Super-over rows get neutral rem defaults.

Labels live in ``label_*`` columns and are never features. Use
``FEATURE_COLUMNS`` for model inputs; ``KEY_COLUMNS`` join back to the
canonical tables.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict, deque
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from cricket_predictor.competitions import (
    ALL_COMPETITIONS,
    FORMAT_MAX_BOWLER_OVERS,
    LEGAL_BALLS_PER_DAY,
    NEW_BALL_OVERS,
    format_of,
    phase_for_over,
    scheduled_days_of,
    team_key,
)
from cricket_predictor.features.reference import (
    attribute_features,
    load_player_attributes,
    load_venue_physics,
    venue_physics_features,
)

KEY_COLUMNS: list[str] = [
    "delivery_id",
    "match_id",
    "competition_id",
    "match_date",
    "innings_index",
    "delivery_index_in_innings",
    "delivery_index_in_over",
    "striker_id",
    "non_striker_id",
    "bowler_id",
    "venue_id",
]

LABEL_COLUMNS: list[str] = [
    "label_delivery_type",
    "label_is_wide",
    "label_is_no_ball",
    "label_is_legal",
    "label_wicket",
    "label_bowler_wicket",
    "label_striker_dismissed",
    "label_dismissal_kind",
    "label_runs_total",
    "label_runs_batter",
    "label_runs_extras",
    "label_outcome_class",
]

_FORM_WINDOWS = (30, 100, 300)

FEATURE_COLUMNS: list[str] = [
    # Match state
    "competition",
    "season_start_year",
    "rules_version",
    "is_super_over",
    "innings_number",
    "over_number",
    "ball_in_over",
    "phase",
    "batting_team",
    "bowling_team",
    "toss_decision",
    "batting_team_won_toss",
    "score_before",
    "wickets_before",
    "wickets_remaining",
    "legal_balls_before",
    "legal_balls_remaining",
    "current_run_rate",
    "is_chase",
    "target_runs",
    "runs_required",
    "required_run_rate",
    "overs_per_innings",
    "innings_total_legal_balls",
    "legal_balls_remaining_fraction",
    "is_shortened_innings",
    "estimated_ball_age_overs",
    "bowler_balls_remaining_allowance",
    "wickets_balls_resource",
    # Batter / partnership current-innings state
    "batter_batting_position",
    "batter_balls_faced_innings",
    "batter_runs_innings",
    "batter_fours_innings",
    "batter_sixes_innings",
    "batter_dots_innings",
    "batter_runs_per_ball_innings",
    "batter_prev6_balls",
    "batter_prev6_runs",
    "batter_prev6_boundaries",
    "batter_prev6_dots",
    "batter_prev12_balls",
    "batter_prev12_runs",
    "batter_prev12_boundaries",
    "batter_prev12_dots",
    "non_striker_batting_position",
    "non_striker_balls_faced_innings",
    "non_striker_runs_innings",
    "partnership_runs",
    "partnership_balls",
    # Bowler current-match state
    "bowler_attempts_match",
    "bowler_legal_balls_match",
    "bowler_overs_bowled_match",
    "bowler_runs_conceded_match",
    "bowler_wickets_match",
    "bowler_dots_match",
    "bowler_fours_conceded_match",
    "bowler_sixes_conceded_match",
    "bowler_wides_match",
    "bowler_no_balls_match",
    "bowler_legal_balls_current_spell",
    "bowler_overs_since_last_bowled",
    "bowler_prev6_attempts",
    "bowler_prev6_runs_conceded",
    "bowler_prev6_wickets",
    "bowler_prev6_dots",
    "bowler_prev12_attempts",
    "bowler_prev12_runs_conceded",
    "bowler_prev12_wickets",
    "bowler_prev12_dots",
    # Batter career (prior matches only, shrunk)
    "batter_career_matches",
    "batter_days_since_prev_match",
    "batter_matches_prev_30_days",
    "batter_career_balls_faced",
    "batter_career_runs_per_ball",
    "batter_career_dismissal_rate",
    "batter_career_dot_rate",
    "batter_career_four_rate",
    "batter_career_six_rate",
    # Bowler career (prior matches only, shrunk)
    "bowler_career_matches",
    "bowler_days_since_prev_match",
    "bowler_matches_prev_30_days",
    "bowler_career_attempts",
    "bowler_career_legal_balls",
    "bowler_career_runs_conceded_per_legal_ball",
    "bowler_career_wicket_rate_per_legal_ball",
    "bowler_career_dot_rate",
    "bowler_career_four_rate",
    "bowler_career_six_rate",
    "bowler_career_wide_rate",
    "bowler_career_no_ball_rate",
    # Batter-vs-bowler matchup (prior matches only, shrunk)
    "matchup_balls_faced",
    "matchup_runs_per_ball",
    "matchup_dismissal_rate",
    # Venue (prior matches only, shrunk)
    "venue_prior_matches",
    "venue_prior_runs_per_legal_ball",
    "venue_prior_wicket_rate_per_legal_ball",
    "venue_prior_first_innings_runs",
    # Team strength (prior matches only, shrunk)
    "batting_team_prior_matches",
    "batting_team_prior_runs_per_legal_ball",
    "batting_team_prior_wicket_rate_per_legal_ball",
    "bowling_team_prior_matches",
    "bowling_team_prior_runs_conceded_per_legal_ball",
    "bowling_team_prior_wicket_rate_per_legal_ball",
]

# Recent-form windows are generated to keep the three windows consistent.
for _window in _FORM_WINDOWS:
    FEATURE_COLUMNS += [
        f"batter_form_{_window}_balls",
        f"batter_form_{_window}_runs_per_ball",
        f"batter_form_{_window}_dismissal_rate",
        f"batter_form_{_window}_dot_rate",
        f"batter_form_{_window}_boundary_rate",
        f"bowler_form_{_window}_attempts",
        f"bowler_form_{_window}_runs_conceded_per_attempt",
        f"bowler_form_{_window}_wicket_rate",
        f"bowler_form_{_window}_dot_rate",
        f"bowler_form_{_window}_boundary_rate",
        f"bowler_form_{_window}_wide_rate",
    ]

# Milestone 13 multi-day context columns. Emitted for every format
# (limited-overs rows get neutral defaults) so the feature schema is
# one shape; only the Test model selects them (see models.pooled).
TEST_EXTRA_COLUMNS: list[str] = [
    "test_scheduled_days",
    "test_match_legal_balls_before",
    "test_match_balls_remaining_est",
    "test_day_proxy",
    "test_session_proxy",
    "test_ball_age_overs",
    "test_overs_until_new_ball",
    "test_innings_lead",
    "test_prev_innings_runs",
    "test_follow_on_enforced",
    "test_follow_on_margin",
    "test_target_runs_4th",
    "test_runs_required_4th",
    "test_required_rate_4th",
    "test_wickets_in_hand_match",
    "test_draw_pressure",
]

FEATURE_COLUMNS = FEATURE_COLUMNS + TEST_EXTRA_COLUMNS

# --- Milestone 14 families -------------------------------------------------
# Remaining-resource strength (design: artifacts/milestone-14/
# audit-remaining-resources/DESIGN.md). Batting 9 + bowling 9 + flags 2.
REM_COLUMNS: list[str] = [
    "rem_bat_count",
    "rem_bat_next_runs_per_ball",
    "rem_bat_next_dismissal_rate",
    "rem_bat_mean_runs_per_ball",
    "rem_bat_mean_dismissal_rate",
    "rem_bat_boundary_rate",
    "rem_bat_expected_runs",
    "rem_bat_form100_delta",
    "rem_bat_form100_coverage",
    "rem_bowl_conceded_per_ball",
    "rem_bowl_wicket_rate",
    "rem_bowl_dot_rate",
    "rem_bowl_boundary_rate",
    "rem_bowl_wide_rate",
    "rem_bowl_form100_delta",
    "rem_bowl_form100_coverage",
    "rem_bowl_effective_bowlers",
    "rem_bowl_part_timer_share",
    "rem_bat_xi_known",
    "rem_bowl_xi_known",
]

# Experience/workload (audit section 5.2 exact gaps). Windows are
# [match_date - W, match_date) over prior matches, anchored on each
# prior match's end date. The pre-existing *_matches_prev_30_days and
# *_days_since_prev_match columns stay for shipped-model parity; the
# exp_ family is the ablatable increment (28d alongside legacy 30d is
# deliberate so the reference arm is unchanged).
_WORKLOAD_WINDOWS = (7, 14, 28, 90)
EXP_COLUMNS: list[str] = []
for _role, _balls in (("batter", "balls_faced"), ("bowler", "legal_balls")):
    EXP_COLUMNS += [
        f"exp_{_role}_days_since_debut",
        f"exp_{_role}_career_years_log",
        f"exp_{_role}_innings_prior",
        f"exp_{_role}_is_debut",
        f"exp_{_role}_rest_days_prev_match_end",
        f"exp_{_role}_rest_days_log",
    ]
    for _window in _WORKLOAD_WINDOWS:
        EXP_COLUMNS += [
            f"exp_{_role}_{_balls}_prev_{_window}d",
            f"exp_{_role}_matches_prev_{_window}d",
        ]
    EXP_COLUMNS += [
        f"exp_{_role}_acwr",
        f"exp_{_role}_career_matches_log",
        f"exp_{_role}_career_{_balls}_log",
    ]

VENUE_PHYSICS_COLUMNS: list[str] = [
    "venue_altitude_m",
    "venue_altitude_sqrt",
    "venue_altitude_known",
    "venue_coord_precision",
]

ATTR_COLUMNS: list[str] = [
    "attr_batter_batting_hand",
    "attr_non_striker_batting_hand",
    "attr_bowler_bowling_arm",
    "attr_bowler_bowling_type",
    "attr_bowler_bowling_subtype",
    "attr_matchup_same_hand",
    "attr_matchup_hand_x_type",
    "attr_pair_left_right",
]

AGE_COLUMNS: list[str] = [
    f"age_{_role}_{_suffix}"
    for _role in ("batter", "non_striker", "bowler")
    for _suffix in ("years", "years_sq", "known")
]

M14_COLUMNS: list[str] = (
    REM_COLUMNS + EXP_COLUMNS + VENUE_PHYSICS_COLUMNS + ATTR_COLUMNS + AGE_COLUMNS
)
FEATURE_COLUMNS = FEATURE_COLUMNS + M14_COLUMNS


def follow_on_threshold(scheduled_days: int) -> int:
    """Lead needed to enforce the follow-on, by scheduled match length.

    Playing conditions: 200 runs in a 5-day match, 150 in 4-day, 100 in
    3-day, 75 in 2-day, 50 in 1-day.
    """
    return {5: 200, 4: 150, 3: 100, 2: 75, 1: 50}.get(scheduled_days, 200)


# Neutral priors used only until prior-date data exists to estimate a
# global mean. They are hyperparameters, not statistics of the full dataset.
_FALLBACK_PRIOR = {
    "batter_runs_per_ball": 1.30,
    "batter_dismissal_rate": 0.045,
    "batter_dot_rate": 0.38,
    "batter_four_rate": 0.11,
    "batter_six_rate": 0.055,
    "bowler_runs_conceded_per_legal_ball": 1.35,
    "bowler_wicket_rate": 0.040,
    "bowler_dot_rate": 0.38,
    "bowler_four_rate": 0.11,
    "bowler_six_rate": 0.055,
    "bowler_wide_rate": 0.033,
    "bowler_no_ball_rate": 0.004,
    "runs_per_legal_ball": 1.35,
    "wicket_rate_per_legal_ball": 0.040,
    "first_innings_runs": 165.0,
}

# Neutral ODI/List A priors, same role. Scoring is slower and wickets
# rarer per ball than T20; first-innings par is around 270.
_FALLBACK_PRIOR_ODI = {
    "batter_runs_per_ball": 0.92,
    "batter_dismissal_rate": 0.032,
    "batter_dot_rate": 0.50,
    "batter_four_rate": 0.085,
    "batter_six_rate": 0.022,
    "bowler_runs_conceded_per_legal_ball": 0.95,
    "bowler_wicket_rate": 0.028,
    "bowler_dot_rate": 0.50,
    "bowler_four_rate": 0.085,
    "bowler_six_rate": 0.022,
    "bowler_wide_rate": 0.028,
    "bowler_no_ball_rate": 0.003,
    "runs_per_legal_ball": 0.95,
    "wicket_rate_per_legal_ball": 0.028,
    "first_innings_runs": 270.0,
}

# Neutral multi-day priors, same role. Scoring ~0.55 runs/ball, a wicket
# every ~55 balls, first-innings par around 320.
_FALLBACK_PRIOR_TEST = {
    "batter_runs_per_ball": 0.55,
    "batter_dismissal_rate": 0.017,
    "batter_dot_rate": 0.72,
    "batter_four_rate": 0.045,
    "batter_six_rate": 0.004,
    "bowler_runs_conceded_per_legal_ball": 0.57,
    "bowler_wicket_rate": 0.017,
    "bowler_dot_rate": 0.72,
    "bowler_four_rate": 0.045,
    "bowler_six_rate": 0.004,
    "bowler_wide_rate": 0.004,
    "bowler_no_ball_rate": 0.004,
    "runs_per_legal_ball": 0.57,
    "wicket_rate_per_legal_ball": 0.017,
    "first_innings_runs": 320.0,
}

_FALLBACK_PRIORS = {
    "T20": _FALLBACK_PRIOR,
    "ODI": _FALLBACK_PRIOR_ODI,
    "TEST": _FALLBACK_PRIOR_TEST,
}

# Shrinkage strengths, in units of the exposure denominator.
_BATTER_SHRINKAGE_BALLS = 120.0
_BOWLER_SHRINKAGE_LEGAL_BALLS = 120.0
_BOWLER_SHRINKAGE_ATTEMPTS = 120.0
_MATCHUP_SHRINKAGE_BALLS = 60.0
_VENUE_SHRINKAGE_LEGAL_BALLS = 600.0
_VENUE_SHRINKAGE_MATCHES = 8.0
_TEAM_SHRINKAGE_LEGAL_BALLS = 1200.0
# First-innings totals only count toward venue par once the innings is
# substantially complete, so rain-shortened innings do not distort it.
_MIN_LEGAL_BALLS_FOR_PAR = {"T20": 90, "ODI": 240, "TEST": 300}

_BOWLER_WICKET_KINDS = {
    "bowled",
    "caught",
    "caught and bowled",
    "lbw",
    "stumped",
    "hit wicket",
}

_REQUIRED_MATCH_COLUMNS = {
    "match_id",
    "match_date",
    "season",
    "rules_version",
    "venue_id",
    "toss_winner",
    "toss_decision",
    "overs_per_innings",
    "balls_per_over",
}

_REQUIRED_DELIVERY_COLUMNS = {
    "delivery_id",
    "match_id",
    "innings_index",
    "innings_team",
    "bowling_team",
    "is_super_over",
    "target_runs",
    "target_overs",
    "over_index",
    "delivery_index_in_innings",
    "delivery_index_in_over",
    "legal_balls_before_in_innings",
    "legal_balls_before_in_over",
    "score_before",
    "wickets_before",
    "striker_id",
    "non_striker_id",
    "bowler_id",
    "runs_batter",
    "runs_extras",
    "runs_total",
    "extras_byes",
    "extras_leg_byes",
    "extras_penalty",
    "is_wide",
    "is_no_ball",
    "is_legal_delivery",
    "wicket_count",
    "dismissal_kinds",
    "players_out_ids",
}


class FeatureValidationError(ValueError):
    """Raised when feature inputs or outputs fail validation."""


def _shrunk(numerator: float, exposure: float, prior_mean: float, strength: float) -> float:
    return (numerator + strength * prior_mean) / (exposure + strength)


def _rate(numerator: float, exposure: float, fallback: float) -> float:
    return numerator / exposure if exposure > 0 else fallback


class _RecentWindow:
    """Rolling sums over a player's last 300 balls/attempts.

    Each entry is a tuple of metric values; window sums for 30/100/300 are
    maintained incrementally so a snapshot is O(1) per window.
    """

    __slots__ = ("buffer", "count", "position", "sums", "width")

    def __init__(self, width: int) -> None:
        self.width = width
        self.buffer: list[tuple[float, ...] | None] = [None] * max(_FORM_WINDOWS)
        self.count = 0
        self.position = 0
        self.sums = {window: [0.0] * width for window in _FORM_WINDOWS}

    def append(self, values: tuple[float, ...]) -> None:
        size = len(self.buffer)
        for window in _FORM_WINDOWS:
            window_sums = self.sums[window]
            if self.count >= window:
                old = self.buffer[(self.position - window) % size]
                assert old is not None
                for i in range(self.width):
                    window_sums[i] -= old[i]
            for i in range(self.width):
                window_sums[i] += values[i]
        self.buffer[self.position] = values
        self.position = (self.position + 1) % size
        self.count += 1

    def snapshot(self, window: int) -> tuple[int, list[float]]:
        return min(self.count, window), self.sums[window]


class _CurrentRecent:
    """Rolling prev-6 / prev-12 sums for current-match state."""

    __slots__ = ("entries", "sums12", "sums6", "width")

    def __init__(self, width: int = 3) -> None:
        self.width = width
        self.entries: list[tuple[float, ...]] = []
        self.sums6 = [0] * width
        self.sums12 = [0] * width

    def append(self, values: tuple[float, ...]) -> None:
        entries = self.entries
        if len(entries) >= 6:
            old = entries[-6]
            for i in range(self.width):
                self.sums6[i] -= old[i]
        if len(entries) >= 12:
            old = entries[-12]
            for i in range(self.width):
                self.sums12[i] -= old[i]
        for i in range(self.width):
            self.sums6[i] += values[i]
            self.sums12[i] += values[i]
        entries.append(values)
        if len(entries) > 12:
            entries.pop(0)

    def summary(self, window: int) -> tuple[int, float, float, float]:
        sums = self.sums6 if window == 6 else self.sums12
        return min(len(self.entries), window), sums[0], sums[1], sums[2]


def _new_batter_agg() -> dict[str, float]:
    return {"balls": 0, "runs": 0, "dismissals": 0, "dots": 0, "fours": 0, "sixes": 0}


def _new_bowler_agg() -> dict[str, float]:
    return {
        "attempts": 0,
        "legal": 0,
        "conceded": 0,
        "wickets": 0,
        "dots": 0,
        "fours": 0,
        "sixes": 0,
        "wides": 0,
        "no_balls": 0,
    }


def _new_scoring_agg() -> dict[str, float]:
    return {"legal": 0, "runs": 0, "wickets": 0}


def _delivery_facts(delivery: dict[str, Any]) -> dict[str, Any]:
    """Derived per-delivery facts shared by features, labels and updates."""
    kinds = delivery["dismissal_kinds"] or []
    players_out = delivery["players_out_ids"] or []
    striker_dismissed = delivery["striker_id"] in players_out and "retired hurt" not in kinds
    bowler_wicket = any(kind in _BOWLER_WICKET_KINDS for kind in kinds)
    wicket = any(kind != "retired hurt" for kind in kinds)
    conceded = (
        delivery["runs_total"]
        - (delivery["extras_byes"] or 0)
        - (delivery["extras_leg_byes"] or 0)
        - (delivery["extras_penalty"] or 0)
    )
    return {
        "kinds": kinds,
        "players_out": players_out,
        "striker_dismissed": striker_dismissed,
        "bowler_wicket": bowler_wicket,
        "wicket": wicket,
        "conceded": conceded,
        "ball_faced": not delivery["is_wide"],
        "batter_dot": (
            not delivery["is_wide"] and delivery["runs_batter"] == 0 and not striker_dismissed
        ),
        "bowler_dot": bool(delivery["is_legal_delivery"]) and delivery["runs_total"] == 0,
        "four": delivery["runs_batter"] == 4,
        "six": delivery["runs_batter"] == 6,
    }


# --- Milestone 14 remaining-resource aggregator ---------------------------
# Pure function over snapshot dicts; the simulator assembler mirrors it
# vectorised (simulator/predictors.py) and replay parity pins the two.
REM_DECAY = 0.85
REM_XI_MASK_P = 0.10
_REM_USAGE_PRIOR = {"T20": 14.0, "ODI": 36.0, "TEST": 75.0}
_REM_TEST_HORIZON = 180
# Effective-bowlers fallback when no allocation exists (D=0/empty pool):
# roughly the typical attack size per format.
_REM_EFFECTIVE_FALLBACK = {"T20": 5.0, "ODI": 5.5, "TEST": 4.5}


def xi_masked(match_id: str, team: str, side: str, p_mask: float = REM_XI_MASK_P) -> bool:
    """Deterministic XI-masking augmentation draw for one match-team-side.

    ``side`` is "bat" or "bowl" (masked independently). Hash-based so a
    rebuild reproduces the same masked rows; p=0 disables masking.
    """
    if p_mask <= 0:
        return False
    digest = hashlib.sha256(f"rem-xi-mask|{match_id}|{team}|{side}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < p_mask


def _waterfill(weights: list[float], caps: list[float], total: float) -> list[float]:
    """Proportional allocation subject to caps (order-invariant)."""
    allocation = [0.0] * len(weights)
    remaining = min(total, sum(caps))
    active = [i for i in range(len(weights)) if caps[i] > 0 and weights[i] > 0]
    while remaining > 1e-12 and active:
        weight_sum = sum(weights[i] for i in active)
        if weight_sum <= 0:
            break
        capped = [
            i for i in active if remaining * weights[i] / weight_sum >= caps[i] - allocation[i]
        ]
        if not capped:
            for i in active:
                allocation[i] += remaining * weights[i] / weight_sum
            remaining = 0.0
            break
        for i in capped:
            add = caps[i] - allocation[i]
            allocation[i] = caps[i]
            remaining -= add
        active = [i for i in active if i not in capped]
    return allocation


# Quality tuples extracted once per match from snapshot dicts, so the
# per-delivery aggregator is plain float arithmetic:
#   batter: (runs_per_ball, dismissal_rate, boundary_rate,
#            form100_delta_term, form100_covered, expected_runs_capped)
#   bowler: (conceded, wicket, dot, boundary, wide,
#            form100_delta_term, form100_covered, usage)
BatterQuality = tuple[float, float, float, float, float, float]
BowlerQuality = tuple[float, float, float, float, float, float, float, float]


def batter_quality(snapshot: dict[str, Any], expected_runs_cap: float) -> BatterQuality:
    rpb = float(snapshot["batter_career_runs_per_ball"])
    dismissal = float(snapshot["batter_career_dismissal_rate"])
    covered = (snapshot.get("batter_form_100_balls") or 0) >= 30 and snapshot.get(
        "batter_form_100_runs_per_ball"
    ) is not None
    return (
        rpb,
        dismissal,
        float(snapshot["batter_career_four_rate"]) + float(snapshot["batter_career_six_rate"]),
        float(snapshot["batter_form_100_runs_per_ball"]) - rpb if covered else 0.0,
        1.0 if covered else 0.0,
        min(rpb / max(dismissal, 1e-9), expected_runs_cap),
    )


def bowler_quality(snapshot: dict[str, Any], match_format: str) -> BowlerQuality:
    conceded = float(snapshot["bowler_career_runs_conceded_per_legal_ball"])
    covered = (snapshot.get("bowler_form_100_attempts") or 0) >= 30 and snapshot.get(
        "bowler_form_100_runs_conceded_per_attempt"
    ) is not None
    u0 = _REM_USAGE_PRIOR[match_format]
    inn_per_match = 2.0 if match_format == "TEST" else 1.0
    usage = (float(snapshot.get("bowler_career_legal_balls") or 0) + 4.0 * u0) / (
        float(snapshot.get("bowler_career_matches") or 0) * inn_per_match + 4.0
    )
    return (
        conceded,
        float(snapshot["bowler_career_wicket_rate_per_legal_ball"]),
        float(snapshot["bowler_career_dot_rate"]),
        float(snapshot["bowler_career_four_rate"]) + float(snapshot["bowler_career_six_rate"]),
        float(snapshot["bowler_career_wide_rate"]),
        float(snapshot["bowler_form_100_runs_conceded_per_attempt"]) - conceded if covered else 0.0,
        1.0 if covered else 0.0,
        usage,
    )


def remaining_resource_features(
    *,
    remaining_batters: list[BatterQuality],
    bowling_pool: list[BowlerQuality],
    bowled: list[float],
    prior_batter: BatterQuality,
    prior_bowler: BowlerQuality,
    match_format: str,
    balls_remaining: int,
    legal_balls_before_in_over: int,
    current_bowler_index: int | None,
    bat_xi_known: bool,
    bowl_xi_known: bool,
    super_over: bool = False,
    forced_only_index: int | None = None,
) -> dict[str, Any]:
    """rem_* columns for one delivery from quality tuples.

    ``remaining_batters`` is the selected yet-to-bat list R (XI order,
    truncated to the slots that can still appear); ``bowling_pool`` is
    the bowling XI (first 11) with ``bowled`` legal balls per member
    (this innings, or this match for Test). A substitute current
    bowler outside the XI is appended by the caller and marked
    ``forced_only_index`` (forced mid-over balls, no expected share).
    The simulator assembler mirrors these formulas vectorised.
    """
    if super_over:
        remaining_batters = []
        balls_remaining = 0
        bat_xi_known = bowl_xi_known = False

    if remaining_batters:
        weight_sum = 0.0
        mean_rpb = mean_dis = boundary = form_delta = form_coverage = 0.0
        expected_runs = 0.0
        weight = 1.0
        for rpb, dismissal, bound, delta, covered, exp_runs in remaining_batters:
            weight_sum += weight
            mean_rpb += weight * rpb
            mean_dis += weight * dismissal
            boundary += weight * bound
            form_delta += weight * delta
            form_coverage += weight * covered
            expected_runs += exp_runs
            weight *= REM_DECAY
        batting = {
            "rem_bat_count": len(remaining_batters),
            "rem_bat_next_runs_per_ball": remaining_batters[0][0],
            "rem_bat_next_dismissal_rate": remaining_batters[0][1],
            "rem_bat_mean_runs_per_ball": mean_rpb / weight_sum,
            "rem_bat_mean_dismissal_rate": mean_dis / weight_sum,
            "rem_bat_boundary_rate": boundary / weight_sum,
            "rem_bat_expected_runs": expected_runs,
            "rem_bat_form100_delta": form_delta / weight_sum,
            "rem_bat_form100_coverage": form_coverage / weight_sum,
        }
    else:
        batting = {
            "rem_bat_count": 0,
            "rem_bat_next_runs_per_ball": prior_batter[0],
            "rem_bat_next_dismissal_rate": prior_batter[1],
            "rem_bat_mean_runs_per_ball": prior_batter[0],
            "rem_bat_mean_dismissal_rate": prior_batter[1],
            "rem_bat_boundary_rate": prior_batter[2],
            "rem_bat_expected_runs": 0.0,
            "rem_bat_form100_delta": 0.0,
            "rem_bat_form100_coverage": 0.0,
        }

    is_test = match_format == "TEST"
    horizon = min(balls_remaining, _REM_TEST_HORIZON) if is_test else balls_remaining
    pool = [] if super_over else bowling_pool
    shares: list[float] = []
    if pool and horizon > 0:
        weights_b = [
            0.0
            if i == forced_only_index
            else quality[7] * (math.exp(-bowled[i] / 300.0) if is_test else 1.0)
            for i, quality in enumerate(pool)
        ]
        max_balls = FORMAT_MAX_BOWLER_OVERS[match_format] * 6
        caps = [
            float("inf") if is_test else max(max_balls - bowled[i], 0.0) for i in range(len(pool))
        ]
        forced = 0
        if legal_balls_before_in_over % 6 and current_bowler_index is not None:
            forced = min(6 - legal_balls_before_in_over % 6, horizon)
        allocation = [0.0] * len(pool)
        if forced:
            allocation[current_bowler_index] = float(forced)
            caps[current_bowler_index] = max(caps[current_bowler_index] - forced, 0.0)
        rest = _waterfill(weights_b, caps, float(horizon - forced))
        shares = [(a + r) / horizon for a, r in zip(allocation, rest, strict=True)]

    if pool and horizon > 0 and sum(shares) > 0:
        conceded = wicket = dot = boundary_b = wide = 0.0
        form_delta_b = form_coverage_b = 0.0
        for share, quality in zip(shares, pool, strict=True):
            conceded += share * quality[0]
            wicket += share * quality[1]
            dot += share * quality[2]
            boundary_b += share * quality[3]
            wide += share * quality[4]
            form_delta_b += share * quality[5]
            form_coverage_b += share * quality[6]
        usages = [quality[7] for quality in pool]
        max_usage = max(usages)
        bowling = {
            "rem_bowl_conceded_per_ball": conceded,
            "rem_bowl_wicket_rate": wicket,
            "rem_bowl_dot_rate": dot,
            "rem_bowl_boundary_rate": boundary_b,
            "rem_bowl_wide_rate": wide,
            "rem_bowl_form100_delta": form_delta_b,
            "rem_bowl_form100_coverage": form_coverage_b,
            "rem_bowl_effective_bowlers": 1.0 / sum(s * s for s in shares),
            "rem_bowl_part_timer_share": sum(
                s for s, u in zip(shares, usages, strict=True) if u < 0.2 * max_usage
            ),
        }
    else:
        bowling = {
            "rem_bowl_conceded_per_ball": prior_bowler[0],
            "rem_bowl_wicket_rate": prior_bowler[1],
            "rem_bowl_dot_rate": prior_bowler[2],
            "rem_bowl_boundary_rate": prior_bowler[3],
            "rem_bowl_wide_rate": prior_bowler[4],
            "rem_bowl_form100_delta": 0.0,
            "rem_bowl_form100_coverage": 0.0,
            "rem_bowl_effective_bowlers": _REM_EFFECTIVE_FALLBACK[match_format],
            "rem_bowl_part_timer_share": 0.0,
        }
    return {
        **batting,
        **bowling,
        "rem_bat_xi_known": 1 if bat_xi_known else 0,
        "rem_bowl_xi_known": 1 if bowl_xi_known else 0,
    }


class _PriorState:
    """Aggregates over matches with a date strictly before the current one."""

    def __init__(self, match_format: str = "T20") -> None:
        self.match_format = match_format
        self.fallback_prior = _FALLBACK_PRIORS[match_format]
        self.batter: dict[str, dict[str, float]] = defaultdict(_new_batter_agg)
        self.bowler: dict[str, dict[str, float]] = defaultdict(_new_bowler_agg)
        self.global_batter = _new_batter_agg()
        self.global_bowler = _new_bowler_agg()
        self.batter_form: dict[str, _RecentWindow] = {}
        # (runs, dismissal, dot, boundary)
        self.bowler_form: dict[str, _RecentWindow] = {}
        # (conceded, bowler wicket, dot, boundary, wide)
        self.matchup: dict[tuple[str, str], dict[str, float]] = defaultdict(
            lambda: {"balls": 0, "runs": 0, "dismissals": 0}
        )
        self.venue_scoring: dict[tuple[str, str], dict[str, float]] = defaultdict(_new_scoring_agg)
        self.venue_matches: dict[tuple[str, str], int] = defaultdict(int)
        self.venue_par: dict[tuple[str, str], dict[str, float]] = defaultdict(
            lambda: {"matches": 0, "runs": 0}
        )
        self.global_scoring = _new_scoring_agg()
        self.global_par = {"matches": 0, "runs": 0}
        self.team_batting: dict[tuple[str, str], dict[str, float]] = defaultdict(_new_scoring_agg)
        self.team_bowling: dict[tuple[str, str], dict[str, float]] = defaultdict(_new_scoring_agg)
        self.team_matches: dict[tuple[str, str], int] = defaultdict(int)
        self.player_matches: dict[str, int] = defaultdict(int)
        self.player_last_match: dict[str, date] = {}
        self.player_recent_matches: dict[str, deque[date]] = defaultdict(deque)
        # Milestone 14 experience/workload state (prior matches only).
        self.player_first_match: dict[str, date] = {}
        self.player_last_match_end: dict[str, date] = {}
        self.batter_innings_prior: dict[str, int] = defaultdict(int)
        self.bowler_innings_prior: dict[str, int] = defaultdict(int)
        # Per player: (match end date, balls faced, legal balls bowled)
        # per prior match appeared in. Windows anchor on end date so a
        # multi-day match's workload lands when it finished.
        self.player_workload: dict[str, list[tuple[date, int, int]]] = defaultdict(list)
        # Last-seen XI per (competition, team), first 11 listed; the
        # estimated-XI fallback for rem_* features.
        self.last_xi: dict[tuple[str, str], tuple[str, ...]] = {}

    # -- prior means (prior dates only) ------------------------------------
    def prior(self, name: str) -> float:
        gb, gw, gs = self.global_batter, self.global_bowler, self.global_scoring
        fallback = self.fallback_prior[name]
        if name == "batter_runs_per_ball":
            return _rate(gb["runs"], gb["balls"], fallback)
        if name == "batter_dismissal_rate":
            return _rate(gb["dismissals"], gb["balls"], fallback)
        if name == "batter_dot_rate":
            return _rate(gb["dots"], gb["balls"], fallback)
        if name == "batter_four_rate":
            return _rate(gb["fours"], gb["balls"], fallback)
        if name == "batter_six_rate":
            return _rate(gb["sixes"], gb["balls"], fallback)
        if name == "bowler_runs_conceded_per_legal_ball":
            return _rate(gw["conceded"], gw["legal"], fallback)
        if name == "bowler_wicket_rate":
            return _rate(gw["wickets"], gw["legal"], fallback)
        if name == "bowler_dot_rate":
            return _rate(gw["dots"], gw["legal"], fallback)
        if name == "bowler_four_rate":
            return _rate(gw["fours"], gw["legal"], fallback)
        if name == "bowler_six_rate":
            return _rate(gw["sixes"], gw["legal"], fallback)
        if name == "bowler_wide_rate":
            return _rate(gw["wides"], gw["attempts"], fallback)
        if name == "bowler_no_ball_rate":
            return _rate(gw["no_balls"], gw["attempts"], fallback)
        if name == "runs_per_legal_ball":
            return _rate(gs["runs"], gs["legal"], fallback)
        if name == "wicket_rate_per_legal_ball":
            return _rate(gs["wickets"], gs["legal"], fallback)
        if name == "first_innings_runs":
            # Shrink the global mean itself: early on it rests on very few
            # matches (the first IPL innings totalled 222).
            return _shrunk(
                self.global_par["runs"],
                self.global_par["matches"],
                fallback,
                _VENUE_SHRINKAGE_MATCHES,
            )
        raise KeyError(name)

    # -- snapshots ----------------------------------------------------------
    def _appearance(self, player_id: str, match_date: date, prefix: str) -> dict[str, Any]:
        last = self.player_last_match.get(player_id)
        recent = self.player_recent_matches.get(player_id)
        cutoff = match_date - timedelta(days=30)
        recent_count = sum(1 for played in recent if played >= cutoff) if recent else 0
        return {
            f"{prefix}_career_matches": self.player_matches.get(player_id, 0),
            f"{prefix}_days_since_prev_match": (match_date - last).days if last else None,
            f"{prefix}_matches_prev_30_days": recent_count,
        }

    def _experience(
        self, player_id: str, match_date: date, role: str, career_balls: float
    ) -> dict[str, Any]:
        """exp_{role}_* columns from prior-match state only."""
        first = self.player_first_match.get(player_id)
        is_debut = first is None
        days_since_debut = 0 if is_debut else max((match_date - first).days, 0)
        last_end = self.player_last_match_end.get(player_id)
        rest = None if last_end is None else max((match_date - last_end).days, 0)
        history = self.player_workload.get(player_id) or []
        balls_index = 1 if role == "batter" else 2
        features: dict[str, Any] = {
            f"exp_{role}_days_since_debut": days_since_debut,
            f"exp_{role}_career_years_log": math.log1p(days_since_debut / 365.25),
            f"exp_{role}_innings_prior": (
                self.batter_innings_prior.get(player_id, 0)
                if role == "batter"
                else self.bowler_innings_prior.get(player_id, 0)
            ),
            f"exp_{role}_is_debut": 1 if is_debut else 0,
            f"exp_{role}_rest_days_prev_match_end": rest,
            f"exp_{role}_rest_days_log": (None if rest is None else math.log1p(min(rest, 365))),
        }
        window_balls: dict[int, int] = {}
        for window in _WORKLOAD_WINDOWS:
            cutoff = match_date - timedelta(days=window)
            balls = 0
            matches = 0
            for end_date, faced, bowled in history:
                if cutoff <= end_date < match_date:
                    balls += faced if balls_index == 1 else bowled
                    matches += 1
            window_balls[window] = balls
            balls_name = "balls_faced" if role == "batter" else "legal_balls"
            features[f"exp_{role}_{balls_name}_prev_{window}d"] = balls
            features[f"exp_{role}_matches_prev_{window}d"] = matches
        features[f"exp_{role}_acwr"] = min(window_balls[7] / max(window_balls[28] / 4.0, 1.0), 4.0)
        features[f"exp_{role}_career_matches_log"] = math.log1p(
            self.player_matches.get(player_id, 0)
        )
        balls_name = "balls_faced" if role == "batter" else "legal_balls"
        features[f"exp_{role}_career_{balls_name}_log"] = math.log1p(career_balls)
        return features

    def batter_snapshot(self, player_id: str, match_date: date) -> dict[str, Any]:
        agg = self.batter.get(player_id) or _new_batter_agg()
        balls = agg["balls"]
        strength = _BATTER_SHRINKAGE_BALLS
        snapshot = self._appearance(player_id, match_date, "batter")
        snapshot.update(
            {
                "batter_career_balls_faced": int(balls),
                "batter_career_runs_per_ball": _shrunk(
                    agg["runs"], balls, self.prior("batter_runs_per_ball"), strength
                ),
                "batter_career_dismissal_rate": _shrunk(
                    agg["dismissals"], balls, self.prior("batter_dismissal_rate"), strength
                ),
                "batter_career_dot_rate": _shrunk(
                    agg["dots"], balls, self.prior("batter_dot_rate"), strength
                ),
                "batter_career_four_rate": _shrunk(
                    agg["fours"], balls, self.prior("batter_four_rate"), strength
                ),
                "batter_career_six_rate": _shrunk(
                    agg["sixes"], balls, self.prior("batter_six_rate"), strength
                ),
            }
        )
        form = self.batter_form.get(player_id)
        for window in _FORM_WINDOWS:
            count, sums = form.snapshot(window) if form else (0, [0.0] * 4)
            snapshot[f"batter_form_{window}_balls"] = count
            snapshot[f"batter_form_{window}_runs_per_ball"] = sums[0] / count if count else None
            snapshot[f"batter_form_{window}_dismissal_rate"] = sums[1] / count if count else None
            snapshot[f"batter_form_{window}_dot_rate"] = sums[2] / count if count else None
            snapshot[f"batter_form_{window}_boundary_rate"] = sums[3] / count if count else None
        snapshot.update(self._experience(player_id, match_date, "batter", balls))
        return snapshot

    def bowler_snapshot(self, player_id: str, match_date: date) -> dict[str, Any]:
        agg = self.bowler.get(player_id) or _new_bowler_agg()
        legal, attempts = agg["legal"], agg["attempts"]
        snapshot = self._appearance(player_id, match_date, "bowler")
        snapshot.update(
            {
                "bowler_career_attempts": int(attempts),
                "bowler_career_legal_balls": int(legal),
                "bowler_career_runs_conceded_per_legal_ball": _shrunk(
                    agg["conceded"],
                    legal,
                    self.prior("bowler_runs_conceded_per_legal_ball"),
                    _BOWLER_SHRINKAGE_LEGAL_BALLS,
                ),
                "bowler_career_wicket_rate_per_legal_ball": _shrunk(
                    agg["wickets"],
                    legal,
                    self.prior("bowler_wicket_rate"),
                    _BOWLER_SHRINKAGE_LEGAL_BALLS,
                ),
                "bowler_career_dot_rate": _shrunk(
                    agg["dots"],
                    legal,
                    self.prior("bowler_dot_rate"),
                    _BOWLER_SHRINKAGE_LEGAL_BALLS,
                ),
                "bowler_career_four_rate": _shrunk(
                    agg["fours"],
                    legal,
                    self.prior("bowler_four_rate"),
                    _BOWLER_SHRINKAGE_LEGAL_BALLS,
                ),
                "bowler_career_six_rate": _shrunk(
                    agg["sixes"],
                    legal,
                    self.prior("bowler_six_rate"),
                    _BOWLER_SHRINKAGE_LEGAL_BALLS,
                ),
                "bowler_career_wide_rate": _shrunk(
                    agg["wides"],
                    attempts,
                    self.prior("bowler_wide_rate"),
                    _BOWLER_SHRINKAGE_ATTEMPTS,
                ),
                "bowler_career_no_ball_rate": _shrunk(
                    agg["no_balls"],
                    attempts,
                    self.prior("bowler_no_ball_rate"),
                    _BOWLER_SHRINKAGE_ATTEMPTS,
                ),
            }
        )
        form = self.bowler_form.get(player_id)
        for window in _FORM_WINDOWS:
            count, sums = form.snapshot(window) if form else (0, [0.0] * 5)
            snapshot[f"bowler_form_{window}_attempts"] = count
            snapshot[f"bowler_form_{window}_runs_conceded_per_attempt"] = (
                sums[0] / count if count else None
            )
            snapshot[f"bowler_form_{window}_wicket_rate"] = sums[1] / count if count else None
            snapshot[f"bowler_form_{window}_dot_rate"] = sums[2] / count if count else None
            snapshot[f"bowler_form_{window}_boundary_rate"] = sums[3] / count if count else None
            snapshot[f"bowler_form_{window}_wide_rate"] = sums[4] / count if count else None
        snapshot.update(self._experience(player_id, match_date, "bowler", legal))
        return snapshot

    def matchup_snapshot(self, batter_id: str, bowler_id: str) -> dict[str, Any]:
        agg = self.matchup.get((batter_id, bowler_id)) or {"balls": 0, "runs": 0, "dismissals": 0}
        return {
            "matchup_balls_faced": int(agg["balls"]),
            "matchup_runs_per_ball": _shrunk(
                agg["runs"],
                agg["balls"],
                self.prior("batter_runs_per_ball"),
                _MATCHUP_SHRINKAGE_BALLS,
            ),
            "matchup_dismissal_rate": _shrunk(
                agg["dismissals"],
                agg["balls"],
                self.prior("batter_dismissal_rate"),
                _MATCHUP_SHRINKAGE_BALLS,
            ),
        }

    def effective_xi(
        self,
        match: dict[str, Any],
        team: str,
        side: str,
        *,
        mask: bool = True,
    ) -> tuple[tuple[str, ...], bool]:
        """(XI first-11, known flag) for one match-team-side.

        Exact XI from the match row unless masking augmentation hides
        it (or it is absent), in which case the last-seen XI for the
        team/competition from prior dates is the estimate. An empty
        tuple means no estimate exists; callers fill synthetic unknown
        players (prior-mean snapshots).
        """
        competition_id = match.get("competition_id") or "ipl"
        exact: tuple[str, ...] = ()
        for team_field, ids_field in (
            ("team_1", "team_1_player_ids"),
            ("team_2", "team_2_player_ids"),
        ):
            if match.get(team_field) == team:
                exact = tuple((match.get(ids_field) or [])[:11])
        masked = mask and xi_masked(str(match.get("match_id")), team, side)
        if exact and not masked:
            return exact, True
        return self.last_xi.get((competition_id, team), ()), False

    def venue_snapshot(self, venue_id: str | None, competition_id: str = "ipl") -> dict[str, Any]:
        key = (competition_id, venue_id or "")
        scoring = self.venue_scoring.get(key) or _new_scoring_agg()
        par = self.venue_par.get(key) or {"matches": 0, "runs": 0}
        return {
            "venue_prior_matches": self.venue_matches.get(key, 0),
            "venue_prior_runs_per_legal_ball": _shrunk(
                scoring["runs"],
                scoring["legal"],
                self.prior("runs_per_legal_ball"),
                _VENUE_SHRINKAGE_LEGAL_BALLS,
            ),
            "venue_prior_wicket_rate_per_legal_ball": _shrunk(
                scoring["wickets"],
                scoring["legal"],
                self.prior("wicket_rate_per_legal_ball"),
                _VENUE_SHRINKAGE_LEGAL_BALLS,
            ),
            "venue_prior_first_innings_runs": _shrunk(
                par["runs"],
                par["matches"],
                self.prior("first_innings_runs"),
                _VENUE_SHRINKAGE_MATCHES,
            ),
        }

    def team_snapshot(
        self, batting_team: str, bowling_team: str, competition_id: str = "ipl"
    ) -> dict[str, Any]:
        batting_key = (competition_id, batting_team)
        bowling_key = (competition_id, bowling_team)
        batting = self.team_batting.get(batting_key) or _new_scoring_agg()
        bowling = self.team_bowling.get(bowling_key) or _new_scoring_agg()
        return {
            "batting_team_prior_matches": self.team_matches.get(batting_key, 0),
            "batting_team_prior_runs_per_legal_ball": _shrunk(
                batting["runs"],
                batting["legal"],
                self.prior("runs_per_legal_ball"),
                _TEAM_SHRINKAGE_LEGAL_BALLS,
            ),
            "batting_team_prior_wicket_rate_per_legal_ball": _shrunk(
                batting["wickets"],
                batting["legal"],
                self.prior("wicket_rate_per_legal_ball"),
                _TEAM_SHRINKAGE_LEGAL_BALLS,
            ),
            "bowling_team_prior_matches": self.team_matches.get(bowling_key, 0),
            "bowling_team_prior_runs_conceded_per_legal_ball": _shrunk(
                bowling["runs"],
                bowling["legal"],
                self.prior("runs_per_legal_ball"),
                _TEAM_SHRINKAGE_LEGAL_BALLS,
            ),
            "bowling_team_prior_wicket_rate_per_legal_ball": _shrunk(
                bowling["wickets"],
                bowling["legal"],
                self.prior("wicket_rate_per_legal_ball"),
                _TEAM_SHRINKAGE_LEGAL_BALLS,
            ),
        }

    # -- updates (applied only after a whole date batch is featurised) -----
    def apply_match(
        self,
        match: dict[str, Any],
        deliveries: list[dict[str, Any]],
        facts_list: list[dict[str, Any]],
    ) -> None:
        match_date = match["match_date"]
        competition_id = match.get("competition_id") or "ipl"
        venue_key = (competition_id, match["venue_id"])
        # Match end date (multi-day rest/workload anchor); the canonical
        # ``dates`` list may be absent in synthetic/legacy tables.
        match_dates = [d for d in (match.get("dates") or []) if d is not None]
        match_end = max(match_dates) if match_dates else match_date
        players: set[str] = set()
        faced_by_player: dict[str, int] = defaultdict(int)
        bowled_by_player: dict[str, int] = defaultdict(int)
        batter_innings: set[tuple[int, str]] = set()
        bowler_innings: set[tuple[int, str]] = set()
        first_innings_runs = 0
        first_innings_legal = 0
        teams: set[str] = set()
        for delivery, facts in zip(deliveries, facts_list, strict=True):
            players.update(
                [delivery["striker_id"], delivery["non_striker_id"], delivery["bowler_id"]]
            )
            players.update(delivery["players_out_ids"] or [])
            teams.update([delivery["innings_team"], delivery["bowling_team"]])
            if delivery["is_super_over"]:
                continue
            if facts["ball_faced"]:
                faced_by_player[delivery["striker_id"]] += 1
            if delivery["is_legal_delivery"]:
                bowled_by_player[delivery["bowler_id"]] += 1
            batter_innings.add((delivery["innings_index"], delivery["striker_id"]))
            batter_innings.add((delivery["innings_index"], delivery["non_striker_id"]))
            bowler_innings.add((delivery["innings_index"], delivery["bowler_id"]))
            if delivery["innings_index"] == 1:
                first_innings_runs += delivery["runs_total"]
                first_innings_legal += int(bool(delivery["is_legal_delivery"]))
            self._apply_delivery(delivery, facts)
            venue = self.venue_scoring[venue_key]
            self._apply_scoring(venue, delivery, facts)
            self._apply_scoring(self.global_scoring, delivery, facts)
            self._apply_scoring(
                self.team_batting[(competition_id, delivery["innings_team"])], delivery, facts
            )
            self._apply_scoring(
                self.team_bowling[(competition_id, delivery["bowling_team"])], delivery, facts
            )
        for player_id in players:
            self.player_matches[player_id] += 1
            self.player_last_match[player_id] = match_date
            self.player_first_match.setdefault(player_id, match_date)
            self.player_last_match_end[player_id] = match_end
            self.player_workload[player_id].append(
                (match_end, faced_by_player.get(player_id, 0), bowled_by_player.get(player_id, 0))
            )
            recent = self.player_recent_matches[player_id]
            recent.append(match_date)
            cutoff = match_date - timedelta(days=30)
            while recent and recent[0] < cutoff:
                recent.popleft()
        for _innings, player_id in batter_innings:
            self.batter_innings_prior[player_id] += 1
        for _innings, player_id in bowler_innings:
            self.bowler_innings_prior[player_id] += 1
        for team_field, ids_field in (
            ("team_1", "team_1_player_ids"),
            ("team_2", "team_2_player_ids"),
        ):
            team = match.get(team_field)
            xi = tuple((match.get(ids_field) or [])[:11])
            if team and xi:
                self.last_xi[(competition_id, team)] = xi
        for team in teams:
            self.team_matches[(competition_id, team)] += 1
        self.venue_matches[venue_key] += 1
        if first_innings_legal >= _MIN_LEGAL_BALLS_FOR_PAR[self.match_format]:
            par = self.venue_par[venue_key]
            par["matches"] += 1
            par["runs"] += first_innings_runs
            self.global_par["matches"] += 1
            self.global_par["runs"] += first_innings_runs

    @staticmethod
    def _apply_scoring(
        agg: dict[str, float], delivery: dict[str, Any], facts: dict[str, Any]
    ) -> None:
        agg["legal"] += int(bool(delivery["is_legal_delivery"]))
        agg["runs"] += delivery["runs_total"]
        agg["wickets"] += int(facts["wicket"])

    def _apply_delivery(self, delivery: dict[str, Any], facts: dict[str, Any]) -> None:
        if facts["ball_faced"]:
            for agg in (self.batter[delivery["striker_id"]], self.global_batter):
                agg["balls"] += 1
                agg["runs"] += delivery["runs_batter"]
                agg["dismissals"] += int(facts["striker_dismissed"])
                agg["dots"] += int(facts["batter_dot"])
                agg["fours"] += int(facts["four"])
                agg["sixes"] += int(facts["six"])
            form = self.batter_form.setdefault(delivery["striker_id"], _RecentWindow(4))
            form.append(
                (
                    float(delivery["runs_batter"]),
                    float(facts["striker_dismissed"]),
                    float(facts["batter_dot"]),
                    float(facts["four"] or facts["six"]),
                )
            )
            matchup = self.matchup[(delivery["striker_id"], delivery["bowler_id"])]
            matchup["balls"] += 1
            matchup["runs"] += delivery["runs_batter"]
            matchup["dismissals"] += int(facts["striker_dismissed"])
        for agg in (self.bowler[delivery["bowler_id"]], self.global_bowler):
            agg["attempts"] += 1
            agg["legal"] += int(bool(delivery["is_legal_delivery"]))
            agg["conceded"] += facts["conceded"]
            agg["wickets"] += int(facts["bowler_wicket"])
            agg["dots"] += int(facts["bowler_dot"])
            agg["fours"] += int(facts["four"])
            agg["sixes"] += int(facts["six"])
            agg["wides"] += int(bool(delivery["is_wide"]))
            agg["no_balls"] += int(bool(delivery["is_no_ball"]))
        bowler_form = self.bowler_form.setdefault(delivery["bowler_id"], _RecentWindow(5))
        bowler_form.append(
            (
                float(facts["conceded"]),
                float(facts["bowler_wicket"]),
                float(facts["bowler_dot"]),
                float(facts["four"] or facts["six"]),
                float(bool(delivery["is_wide"])),
            )
        )


class _MatchState:
    """Ball-by-ball current-match state; reset for every match."""

    def __init__(self) -> None:
        self.positions: dict[int, dict[str, int]] = defaultdict(dict)
        self.batter_innings: dict[tuple[int, str], dict[str, Any]] = {}
        self.partnership: dict[int, dict[str, int]] = defaultdict(lambda: {"runs": 0, "balls": 0})
        self.bowler_match: dict[str, dict[str, Any]] = {}
        self.spell: dict[tuple[int, str], dict[str, Any]] = {}
        # Milestone 14 rem_*: batters appeared per innings (crease pair
        # included from the delivery they first appear on) and legal
        # balls per (innings, bowler).
        self.appeared: dict[int, set[str]] = defaultdict(set)
        self.bowler_innings_legal: dict[tuple[int, str], int] = defaultdict(int)

    def _position(self, innings: int, player_id: str) -> int:
        positions = self.positions[innings]
        if player_id not in positions:
            positions[player_id] = len(positions) + 1
        return positions[player_id]

    def _batter(self, innings: int, player_id: str) -> dict[str, Any]:
        return self.batter_innings.setdefault(
            (innings, player_id),
            {
                "balls": 0,
                "runs": 0,
                "fours": 0,
                "sixes": 0,
                "dots": 0,
                "recent": _CurrentRecent(),
            },
        )

    def _bowler(self, player_id: str) -> dict[str, Any]:
        return self.bowler_match.setdefault(
            player_id,
            {
                "attempts": 0,
                "legal": 0,
                "conceded": 0,
                "wickets": 0,
                "dots": 0,
                "fours": 0,
                "sixes": 0,
                "wides": 0,
                "no_balls": 0,
                "recent": _CurrentRecent(),
            },
        )

    def snapshot(self, delivery: dict[str, Any]) -> dict[str, Any]:
        innings = delivery["innings_index"]
        self.appeared[innings].update([delivery["striker_id"], delivery["non_striker_id"]])
        striker = self._batter(innings, delivery["striker_id"])
        non_striker = self._batter(innings, delivery["non_striker_id"])
        bowler = self._bowler(delivery["bowler_id"])
        partnership = self.partnership[innings]

        spell = self.spell.setdefault(
            (innings, delivery["bowler_id"]),
            {"legal": 0, "last_over": None, "overs_since": None},
        )
        over = delivery["over_index"]
        if spell["last_over"] != over:
            if spell["last_over"] is None:
                spell["overs_since"] = None
                spell["legal"] = 0
            else:
                spell["overs_since"] = over - spell["last_over"] - 1
                # A spell continues across the single rest over imposed by
                # the no-consecutive-overs rule; a longer gap starts a new one.
                if over - spell["last_over"] > 2:
                    spell["legal"] = 0
            spell["last_over"] = over

        batter_prev6 = striker["recent"].summary(6)
        batter_prev12 = striker["recent"].summary(12)
        bowler_prev6 = bowler["recent"].summary(6)
        bowler_prev12 = bowler["recent"].summary(12)
        return {
            "batter_batting_position": self._position(innings, delivery["striker_id"]),
            "batter_balls_faced_innings": striker["balls"],
            "batter_runs_innings": striker["runs"],
            "batter_fours_innings": striker["fours"],
            "batter_sixes_innings": striker["sixes"],
            "batter_dots_innings": striker["dots"],
            "batter_runs_per_ball_innings": (
                striker["runs"] / striker["balls"] if striker["balls"] else None
            ),
            "batter_prev6_balls": batter_prev6[0],
            "batter_prev6_runs": batter_prev6[1],
            "batter_prev6_boundaries": batter_prev6[2],
            "batter_prev6_dots": batter_prev6[3],
            "batter_prev12_balls": batter_prev12[0],
            "batter_prev12_runs": batter_prev12[1],
            "batter_prev12_boundaries": batter_prev12[2],
            "batter_prev12_dots": batter_prev12[3],
            "non_striker_batting_position": self._position(innings, delivery["non_striker_id"]),
            "non_striker_balls_faced_innings": non_striker["balls"],
            "non_striker_runs_innings": non_striker["runs"],
            "partnership_runs": partnership["runs"],
            "partnership_balls": partnership["balls"],
            "bowler_attempts_match": bowler["attempts"],
            "bowler_legal_balls_match": bowler["legal"],
            "bowler_overs_bowled_match": bowler["legal"] / 6,
            "bowler_runs_conceded_match": bowler["conceded"],
            "bowler_wickets_match": bowler["wickets"],
            "bowler_dots_match": bowler["dots"],
            "bowler_fours_conceded_match": bowler["fours"],
            "bowler_sixes_conceded_match": bowler["sixes"],
            "bowler_wides_match": bowler["wides"],
            "bowler_no_balls_match": bowler["no_balls"],
            "bowler_legal_balls_current_spell": spell["legal"],
            "bowler_overs_since_last_bowled": spell["overs_since"],
            "bowler_prev6_attempts": bowler_prev6[0],
            "bowler_prev6_runs_conceded": bowler_prev6[1],
            "bowler_prev6_wickets": bowler_prev6[2],
            "bowler_prev6_dots": bowler_prev6[3],
            "bowler_prev12_attempts": bowler_prev12[0],
            "bowler_prev12_runs_conceded": bowler_prev12[1],
            "bowler_prev12_wickets": bowler_prev12[2],
            "bowler_prev12_dots": bowler_prev12[3],
        }

    def apply(self, delivery: dict[str, Any], facts: dict[str, Any]) -> None:
        innings = delivery["innings_index"]
        striker = self._batter(innings, delivery["striker_id"])
        if facts["ball_faced"]:
            striker["balls"] += 1
            striker["runs"] += delivery["runs_batter"]
            striker["fours"] += int(facts["four"])
            striker["sixes"] += int(facts["six"])
            striker["dots"] += int(facts["batter_dot"])
            striker["recent"].append(
                (
                    delivery["runs_batter"],
                    int(facts["four"] or facts["six"]),
                    int(facts["batter_dot"]),
                )
            )
        bowler = self._bowler(delivery["bowler_id"])
        bowler["attempts"] += 1
        bowler["legal"] += int(bool(delivery["is_legal_delivery"]))
        self.bowler_innings_legal[(innings, delivery["bowler_id"])] += int(
            bool(delivery["is_legal_delivery"])
        )
        bowler["conceded"] += facts["conceded"]
        bowler["wickets"] += int(facts["bowler_wicket"])
        bowler["dots"] += int(facts["bowler_dot"])
        bowler["fours"] += int(facts["four"])
        bowler["sixes"] += int(facts["six"])
        bowler["wides"] += int(bool(delivery["is_wide"]))
        bowler["no_balls"] += int(bool(delivery["is_no_ball"]))
        bowler["recent"].append(
            (facts["conceded"], int(facts["bowler_wicket"]), int(facts["bowler_dot"]))
        )
        spell = self.spell[(innings, delivery["bowler_id"])]
        spell["legal"] += int(bool(delivery["is_legal_delivery"]))
        partnership = self.partnership[innings]
        if delivery["wicket_count"]:
            partnership["runs"] = 0
            partnership["balls"] = 0
        else:
            partnership["runs"] += delivery["runs_total"]
            partnership["balls"] += int(facts["ball_faced"])


def _season_start_year(season: Any) -> int | None:
    text = str(season)[:4]
    return int(text) if text.isdigit() else None


def _test_context_features(
    competition_id: str,
    delivery: dict[str, Any],
    innings_totals: list[dict[str, Any]],
) -> dict[str, Any]:
    """Multi-day match context from completed innings + current state.

    ``innings_totals`` holds final totals for innings before the current
    one (team/runs/wickets/legal_balls). Everything here is known before
    the delivery: completed innings, current score/wickets/balls.
    """
    scheduled_days = scheduled_days_of(competition_id) or 5
    budget = scheduled_days * LEGAL_BALLS_PER_DAY
    legal_before = delivery["legal_balls_before_in_innings"]
    match_legal_before = sum(entry["legal_balls"] for entry in innings_totals) + legal_before
    balls_remaining_est = max(budget - match_legal_before, 0)
    innings_number = delivery["innings_index"]
    batting_team = delivery["innings_team"]
    batting_prev = sum(entry["runs"] for entry in innings_totals if entry["team"] == batting_team)
    other_total = sum(entry["runs"] for entry in innings_totals if entry["team"] != batting_team)
    score = delivery["score_before"]
    wickets = delivery["wickets_before"]
    lead = batting_prev + score - other_total
    prev_innings_runs = innings_totals[-1]["runs"] if innings_totals else None
    follow_on_enforced = bool(
        innings_number == 3
        and len(innings_totals) >= 2
        and innings_totals[1]["team"] == batting_team
    )
    threshold = follow_on_threshold(scheduled_days)
    if innings_number == 2 and innings_totals:
        # Runs still needed to avoid the follow-on (<=0 once safe):
        # batting side must reach first-innings total - threshold + 1.
        follow_on_margin = (innings_totals[0]["runs"] - threshold + 1) - score
    else:
        follow_on_margin = None
    target_4th = None
    runs_required_4th = None
    required_rate_4th = None
    if innings_number >= 4:
        target_4th = other_total - batting_prev + 1
        runs_required_4th = max(target_4th - score, 0)
        if balls_remaining_est > 0:
            required_rate_4th = runs_required_4th / (balls_remaining_est / 6)
    wickets_in_hand = max(10 - wickets, 0) + (10 if innings_number <= 2 else 0)
    draw_pressure = min(
        balls_remaining_est / max(wickets_in_hand * 54, 1),
        3.0,
    )
    cycle_overs = (legal_before // 6) % NEW_BALL_OVERS
    return {
        "test_scheduled_days": scheduled_days,
        "test_match_legal_balls_before": match_legal_before,
        "test_match_balls_remaining_est": balls_remaining_est,
        "test_day_proxy": min(match_legal_before // LEGAL_BALLS_PER_DAY + 1, scheduled_days),
        "test_session_proxy": (match_legal_before % LEGAL_BALLS_PER_DAY)
        // (LEGAL_BALLS_PER_DAY // 3),
        "test_ball_age_overs": (legal_before % (NEW_BALL_OVERS * 6)) / 6,
        "test_overs_until_new_ball": (NEW_BALL_OVERS - cycle_overs) % NEW_BALL_OVERS,
        "test_innings_lead": lead,
        "test_prev_innings_runs": prev_innings_runs,
        "test_follow_on_enforced": follow_on_enforced,
        "test_follow_on_margin": follow_on_margin,
        "test_target_runs_4th": target_4th,
        "test_runs_required_4th": runs_required_4th,
        "test_required_rate_4th": required_rate_4th,
        "test_wickets_in_hand_match": wickets_in_hand,
        "test_draw_pressure": draw_pressure,
        "_budget": budget,
        "_target_4th": target_4th,
    }


def _default_test_extra() -> dict[str, Any]:
    """Neutral TEST_EXTRA_COLUMNS values for limited-overs rows."""
    return {
        "test_scheduled_days": 0,
        "test_match_legal_balls_before": 0,
        "test_match_balls_remaining_est": 0,
        "test_day_proxy": 0,
        "test_session_proxy": 0,
        "test_ball_age_overs": 0.0,
        "test_overs_until_new_ball": 0,
        "test_innings_lead": 0,
        "test_prev_innings_runs": None,
        "test_follow_on_enforced": False,
        "test_follow_on_margin": None,
        "test_target_runs_4th": None,
        "test_runs_required_4th": None,
        "test_required_rate_4th": None,
        "test_wickets_in_hand_match": 0,
        "test_draw_pressure": 0.0,
    }


def _match_state_features(
    match: dict[str, Any],
    delivery: dict[str, Any],
    innings_totals: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    balls_per_over = match["balls_per_over"] or 6
    competition_id = match.get("competition_id") or "ipl"
    match_format = match.get("format") or format_of(competition_id)
    is_test = match_format == "TEST"
    if is_test:
        scheduled_overs = 0
    else:
        scheduled_overs = match["overs_per_innings"] or (50 if match_format == "ODI" else 20)
    test_extra = (
        _test_context_features(competition_id, delivery, innings_totals or [])
        if is_test
        else _default_test_extra()
    )
    if delivery["is_super_over"]:
        total_legal_balls = balls_per_over
        phase = "super_over"
    elif is_test:
        # Scheduled match budget (days x 90 overs); remaining balls are
        # an estimate because rain/time loss is unknowable pre-ball.
        total_legal_balls = test_extra.pop("_budget")
        phase = phase_for_over(match_format, delivery["over_index"])
    else:
        overs = delivery["target_overs"] or scheduled_overs
        total_legal_balls = int(round(overs * balls_per_over))
        phase = phase_for_over(match_format, delivery["over_index"])
    legal_before = delivery["legal_balls_before_in_innings"]
    if is_test and not delivery["is_super_over"]:
        legal_remaining = test_extra["test_match_balls_remaining_est"]
    else:
        legal_remaining = max(total_legal_balls - legal_before, 0)
    score = delivery["score_before"]
    wickets = delivery["wickets_before"]
    max_wickets = 2 if delivery["is_super_over"] else 10
    if is_test:
        target_runs = test_extra.pop("_target_4th")
        is_chase = target_runs is not None
    else:
        target_runs = delivery["target_runs"]
        is_chase = target_runs is not None
    runs_required = max(target_runs - score, 0) if is_chase else None
    wickets_remaining = max(max_wickets - wickets, 0)
    # Ball-age proxy: two new balls (ODI/List A in the modern era) age at
    # half the innings rate; one ball (T20, pre-2011 ODI) ages with overs;
    # multi-day ball age cycles every 80 overs (new-ball window).
    season_year = _season_start_year(match["season"]) or 9999
    two_new_balls = match_format == "ODI" and season_year >= 2011
    if is_test:
        ball_age_overs = test_extra["test_ball_age_overs"]
    else:
        ball_age_overs = legal_before / (12 if two_new_balls else 6)
    return {
        "competition": competition_id,
        "season_start_year": _season_start_year(match["season"]),
        "rules_version": match["rules_version"],
        "is_super_over": bool(delivery["is_super_over"]),
        "innings_number": delivery["innings_index"],
        "over_number": delivery["over_index"] + 1,
        "ball_in_over": delivery["legal_balls_before_in_over"] + 1,
        "phase": phase,
        "batting_team": team_key(competition_id, delivery["innings_team"]),
        "bowling_team": team_key(competition_id, delivery["bowling_team"]),
        "toss_decision": match["toss_decision"],
        "batting_team_won_toss": match["toss_winner"] == delivery["innings_team"],
        "score_before": score,
        "wickets_before": wickets,
        "wickets_remaining": wickets_remaining,
        "legal_balls_before": legal_before,
        "legal_balls_remaining": legal_remaining,
        "current_run_rate": (score / (legal_before / balls_per_over) if legal_before > 0 else None),
        "is_chase": is_chase,
        "target_runs": target_runs,
        "runs_required": runs_required,
        "required_run_rate": (
            runs_required / (legal_remaining / balls_per_over)
            if is_chase and legal_remaining > 0
            else None
        ),
        "overs_per_innings": scheduled_overs,
        "innings_total_legal_balls": total_legal_balls,
        "legal_balls_remaining_fraction": (
            legal_remaining / total_legal_balls if total_legal_balls else 0.0
        ),
        "is_shortened_innings": bool(
            not delivery["is_super_over"]
            and delivery["target_overs"] is not None
            and float(delivery["target_overs"]) < scheduled_overs
        ),
        "estimated_ball_age_overs": ball_age_overs,
        # Filled in by the caller, which knows the bowler's match figures;
        # the assembler computes the same quantity from simulator state.
        "bowler_balls_remaining_allowance": FORMAT_MAX_BOWLER_OVERS[match_format] * 6,
        "wickets_balls_resource": wickets_remaining * legal_remaining,
        **test_extra,
    }


def _labels(delivery: dict[str, Any], facts: dict[str, Any]) -> dict[str, Any]:
    if delivery["is_wide"]:
        delivery_type = "wide"
        outcome_class = "wide"
    elif delivery["is_no_ball"]:
        delivery_type = "no_ball"
        outcome_class = "no_ball"
    else:
        delivery_type = "legal"
        # 10-class target: rare 7+ run deliveries (overthrows; 15 in
        # pooled pre-2026 data, none in IPL) fold into the 6 class.
        outcome_class = "wicket" if facts["wicket"] else str(min(delivery["runs_total"], 6))
    return {
        "label_delivery_type": delivery_type,
        "label_is_wide": bool(delivery["is_wide"]),
        "label_is_no_ball": bool(delivery["is_no_ball"]),
        "label_is_legal": bool(delivery["is_legal_delivery"]),
        "label_wicket": bool(facts["wicket"]),
        "label_bowler_wicket": bool(facts["bowler_wicket"]),
        "label_striker_dismissed": bool(facts["striker_dismissed"]),
        "label_dismissal_kind": facts["kinds"][0] if facts["kinds"] else None,
        "label_runs_total": delivery["runs_total"],
        "label_runs_batter": delivery["runs_batter"],
        "label_runs_extras": delivery["runs_extras"],
        "label_outcome_class": outcome_class,
    }


def _validate_inputs(matches: pl.DataFrame, deliveries: pl.DataFrame) -> None:
    missing_matches = _REQUIRED_MATCH_COLUMNS - set(matches.columns)
    missing_deliveries = _REQUIRED_DELIVERY_COLUMNS - set(deliveries.columns)
    if missing_matches:
        raise FeatureValidationError(f"matches is missing columns: {sorted(missing_matches)}")
    if missing_deliveries:
        raise FeatureValidationError(f"deliveries is missing columns: {sorted(missing_deliveries)}")
    if matches["match_id"].n_unique() != matches.height:
        raise FeatureValidationError("matches contains duplicate match_id values")
    if deliveries["delivery_id"].n_unique() != deliveries.height:
        raise FeatureValidationError("deliveries contains duplicate delivery_id values")
    unknown = set(deliveries["match_id"].to_list()) - set(matches["match_id"].to_list())
    if unknown:
        raise FeatureValidationError(f"deliveries reference unknown matches: {sorted(unknown)}")


_COMPETITION_ID_BY_NAME = {c.name: c.competition_id for c in ALL_COMPETITIONS}
_CHUNK_ROWS = 25_000
_SCHEMA_OVERRIDES = {
    "match_date": pl.Date,
    "competition_id": pl.String,
    "competition": pl.String,
    "label_dismissal_kind": pl.String,
    "label_delivery_type": pl.String,
    "label_outcome_class": pl.String,
    "phase": pl.String,
    "rules_version": pl.String,
    "toss_decision": pl.String,
    "batting_team": pl.String,
    "bowling_team": pl.String,
    "venue_coord_precision": pl.String,
    "attr_batter_batting_hand": pl.String,
    "attr_non_striker_batting_hand": pl.String,
    "attr_bowler_bowling_arm": pl.String,
    "attr_bowler_bowling_type": pl.String,
    "attr_bowler_bowling_subtype": pl.String,
    "attr_matchup_hand_x_type": pl.String,
}


def _with_competition_id(matches: pl.DataFrame) -> pl.DataFrame:
    """Add competition_id to pre-Milestone-8 tables (IPL-only) if absent."""

    if "competition_id" in matches.columns:
        return matches
    if "competition" in matches.columns:
        return matches.with_columns(
            pl.col("competition")
            .replace_strict(_COMPETITION_ID_BY_NAME, default="ipl")
            .alias("competition_id")
        )
    return matches.with_columns(pl.lit("ipl").alias("competition_id"))


def _feature_chunks(matches: pl.DataFrame, deliveries: pl.DataFrame):
    """Yield feature DataFrames in chronological chunks.

    Chunking keeps the pooled build (about 2.5M deliveries) inside memory:
    output rows are materialised 100k at a time and deliveries are sliced
    per match from the columnar frame instead of dict-ified wholesale.
    """

    _validate_inputs(matches, deliveries)
    matches = _with_competition_id(matches)
    if "format" not in matches.columns:
        matches = matches.with_columns(pl.lit("T20").alias("format"))
    formats = set(matches["format"].unique().to_list())
    if len(formats) > 1:
        raise FeatureValidationError(
            f"build_features is per-format; got mixed formats {sorted(formats)}"
        )
    match_format = formats.pop() if formats else "T20"
    # XI/team/dates columns drive rem_*/exp_* when present (canonical
    # tables); absent columns degrade to estimated-XI / start-date
    # behaviour rather than failing legacy/synthetic tables.
    optional_match_columns = {
        "team_1",
        "team_2",
        "team_1_player_ids",
        "team_2_player_ids",
        "dates",
    } & set(matches.columns)
    match_columns = sorted(
        _REQUIRED_MATCH_COLUMNS | {"competition_id", "format"} | optional_match_columns
    )
    match_rows = matches.select(match_columns).sort(["match_date", "match_id"]).to_dicts()
    ordered = deliveries.select(sorted(_REQUIRED_DELIVERY_COLUMNS)).sort(
        ["match_id", "innings_index", "delivery_index_in_innings"]
    )
    del deliveries  # free the unsorted frame (multi-day scale)
    match_id_values = ordered["match_id"].to_list()
    slices: dict[str, tuple[int, int]] = {}
    start = 0
    for i in range(1, len(match_id_values) + 1):
        if i == len(match_id_values) or match_id_values[i] != match_id_values[start]:
            slices[match_id_values[start]] = (start, i)
            start = i
    del match_id_values

    def deliveries_for(match_id: str) -> list[dict[str, Any]]:
        bounds = slices.get(match_id)
        if bounds is None:
            return []
        return ordered.slice(bounds[0], bounds[1] - bounds[0]).to_dicts()

    prior = _PriorState(match_format)
    output: list[dict[str, Any]] = []
    columns = KEY_COLUMNS + FEATURE_COLUMNS + LABEL_COLUMNS
    index = 0
    while index < len(match_rows):
        match_date = match_rows[index]["match_date"]
        batch = []
        while index < len(match_rows) and match_rows[index]["match_date"] == match_date:
            batch.append(match_rows[index])
            index += 1
        # Snapshot caches: prior state does not change inside a date batch.
        batter_cache: dict[str, dict[str, Any]] = {}
        bowler_cache: dict[str, dict[str, Any]] = {}
        matchup_cache: dict[tuple[str, str], dict[str, Any]] = {}
        venue_cache: dict[tuple[str, str], dict[str, Any]] = {}
        team_cache: dict[tuple[str, str, str], dict[str, Any]] = {}
        attr_cache: dict[tuple[str, str, str], dict[str, Any]] = {}
        venue_physics_cache: dict[str, dict[str, Any]] = {}
        prior_batter_snap = prior.batter_snapshot("__prior__", match_date)
        prior_bowler_snap = prior.bowler_snapshot("__prior__", match_date)
        _cap = (
            2.5
            * prior_batter_snap["batter_career_runs_per_ball"]
            / max(prior_batter_snap["batter_career_dismissal_rate"], 1e-9)
        )
        prior_batter = batter_quality(prior_batter_snap, _cap)
        prior_bowler = bowler_quality(prior_bowler_snap, match_format)
        batter_quality_cache: dict[str, BatterQuality] = {}
        bowler_quality_cache: dict[str, BowlerQuality] = {}
        batch_deliveries: dict[str, list[dict[str, Any]]] = {}
        batch_facts: dict[str, list[dict[str, Any]]] = {}
        for match in batch:
            competition_id = match.get("competition_id") or "ipl"
            state = _MatchState()
            match_deliveries = deliveries_for(match["match_id"])
            batch_deliveries[match["match_id"]] = match_deliveries
            match_facts: list[dict[str, Any]] = []
            batch_facts[match["match_id"]] = match_facts
            # Completed-innings totals for multi-day context features;
            # an innings is finalised when the next one starts, using
            # only deliveries already seen.
            innings_totals: list[dict[str, Any]] = []
            current_innings: dict[str, Any] | None = None
            # Effective (possibly masked) XIs per team/side for rem_*.
            xi_cache: dict[tuple[str, str], tuple[tuple[str, ...], bool]] = {}

            def effective(
                team: str,
                side: str,
                _cache: dict = xi_cache,
                _match: dict = match,
            ) -> tuple[tuple[str, ...], bool]:
                if (team, side) not in _cache:
                    _cache[(team, side)] = prior.effective_xi(_match, team, side)
                return _cache[(team, side)]

            for delivery in match_deliveries:
                if current_innings is None or (
                    delivery["innings_index"] != current_innings["innings_index"]
                ):
                    if current_innings is not None:
                        innings_totals.append(current_innings)
                    current_innings = {
                        "innings_index": delivery["innings_index"],
                        "team": delivery["innings_team"],
                        "runs": 0,
                        "wickets": 0,
                        "legal_balls": 0,
                    }
                facts = _delivery_facts(delivery)
                match_facts.append(facts)
                row: dict[str, Any] = {
                    "delivery_id": delivery["delivery_id"],
                    "match_id": delivery["match_id"],
                    "competition_id": competition_id,
                    "match_date": match_date,
                    "innings_index": delivery["innings_index"],
                    "delivery_index_in_innings": delivery["delivery_index_in_innings"],
                    "delivery_index_in_over": delivery["delivery_index_in_over"],
                    "striker_id": delivery["striker_id"],
                    "non_striker_id": delivery["non_striker_id"],
                    "bowler_id": delivery["bowler_id"],
                    "venue_id": match["venue_id"],
                }
                row.update(_match_state_features(match, delivery, innings_totals))
                row.update(state.snapshot(delivery))
                row["bowler_balls_remaining_allowance"] = max(
                    row["bowler_balls_remaining_allowance"] - row["bowler_legal_balls_match"],
                    0,
                )
                striker_id, bowler_id = delivery["striker_id"], delivery["bowler_id"]
                if striker_id not in batter_cache:
                    batter_cache[striker_id] = prior.batter_snapshot(striker_id, match_date)
                if bowler_id not in bowler_cache:
                    bowler_cache[bowler_id] = prior.bowler_snapshot(bowler_id, match_date)
                matchup_key = (striker_id, bowler_id)
                if matchup_key not in matchup_cache:
                    matchup_cache[matchup_key] = prior.matchup_snapshot(striker_id, bowler_id)
                venue_key = (competition_id, match["venue_id"])
                if venue_key not in venue_cache:
                    venue_cache[venue_key] = prior.venue_snapshot(match["venue_id"], competition_id)
                team_key_ = (
                    competition_id,
                    delivery["innings_team"],
                    delivery["bowling_team"],
                )
                if team_key_ not in team_cache:
                    team_cache[team_key_] = prior.team_snapshot(
                        delivery["innings_team"], delivery["bowling_team"], competition_id
                    )
                row.update(batter_cache[striker_id])
                row.update(bowler_cache[bowler_id])
                row.update(matchup_cache[matchup_key])
                row.update(venue_cache[venue_key])
                row.update(team_cache[team_key_])
                # Milestone 14: venue physics + attributes/age (static
                # reference tables) and remaining-resource strength.
                venue_id = match["venue_id"] or ""
                if venue_id not in venue_physics_cache:
                    venue_physics_cache[venue_id] = venue_physics_features(
                        venue_id, load_venue_physics()
                    )
                row.update(venue_physics_cache[venue_id])
                attr_key = (striker_id, delivery["non_striker_id"], bowler_id)
                if attr_key not in attr_cache:
                    attr_cache[attr_key] = attribute_features(
                        striker_id,
                        delivery["non_striker_id"],
                        bowler_id,
                        match_date,
                        load_player_attributes(),
                    )
                row.update(attr_cache[attr_key])
                batting_xi, bat_known = effective(delivery["innings_team"], "bat")
                bowling_xi, bowl_known = effective(delivery["bowling_team"], "bowl")
                appeared = state.appeared[delivery["innings_index"]]
                slots = max(int(row["wickets_remaining"]) - 1, 0)
                if batting_xi:
                    remaining = []
                    for pid in batting_xi:
                        if pid in appeared:
                            continue
                        if len(remaining) >= slots:
                            break
                        quality = batter_quality_cache.get(pid)
                        if quality is None:
                            if pid not in batter_cache:
                                batter_cache[pid] = prior.batter_snapshot(pid, match_date)
                            quality = batter_quality(batter_cache[pid], _cap)
                            batter_quality_cache[pid] = quality
                        remaining.append(quality)
                else:
                    # No XI estimate at all: synthetic unknown fillers.
                    remaining = [prior_batter] * slots
                pool_quality: list[BowlerQuality] = []
                pool_bowled: list[float] = []
                current_index: int | None = None
                forced_only_index: int | None = None
                for pid in bowling_xi:
                    quality_b = bowler_quality_cache.get(pid)
                    if quality_b is None:
                        if pid not in bowler_cache:
                            bowler_cache[pid] = prior.bowler_snapshot(pid, match_date)
                        quality_b = bowler_quality(bowler_cache[pid], match_format)
                        bowler_quality_cache[pid] = quality_b
                    if pid == bowler_id:
                        current_index = len(pool_quality)
                    pool_quality.append(quality_b)
                    pool_bowled.append(
                        state.bowler_match.get(pid, {}).get("legal", 0)
                        if match_format == "TEST"
                        else state.bowler_innings_legal.get((delivery["innings_index"], pid), 0)
                    )
                if current_index is None and bowling_xi:
                    # Substitute bowler outside the first-11 XI: forced
                    # mid-over balls only, no expected allocation share.
                    quality_b = bowler_quality_cache.get(bowler_id)
                    if quality_b is None:
                        quality_b = bowler_quality(bowler_cache[bowler_id], match_format)
                        bowler_quality_cache[bowler_id] = quality_b
                    current_index = forced_only_index = len(pool_quality)
                    pool_quality.append(quality_b)
                    pool_bowled.append(
                        row["bowler_legal_balls_match"]
                        if match_format == "TEST"
                        else state.bowler_innings_legal.get(
                            (delivery["innings_index"], bowler_id), 0
                        )
                    )
                if not bowling_xi:
                    # Synthetic unknown attack (prior-mean quality).
                    pool_quality = [prior_bowler] * 11
                    pool_bowled = [0.0] * 11
                    current_index = 0
                row.update(
                    remaining_resource_features(
                        remaining_batters=remaining,
                        bowling_pool=pool_quality,
                        bowled=pool_bowled,
                        prior_batter=prior_batter,
                        prior_bowler=prior_bowler,
                        match_format=match_format,
                        balls_remaining=int(row["legal_balls_remaining"]),
                        legal_balls_before_in_over=int(delivery["legal_balls_before_in_over"]),
                        current_bowler_index=current_index,
                        bat_xi_known=bat_known,
                        bowl_xi_known=bowl_known,
                        super_over=bool(delivery["is_super_over"]),
                        forced_only_index=forced_only_index,
                    )
                )
                row.update(_labels(delivery, facts))
                output.append(row)
                state.apply(delivery, facts)
                assert current_innings is not None
                current_innings["runs"] = delivery["score_before"] + delivery["runs_total"]
                current_innings["wickets"] = delivery["wickets_before"] + delivery["wicket_count"]
                current_innings["legal_balls"] = delivery["legal_balls_before_in_innings"] + int(
                    bool(delivery["is_legal_delivery"])
                )
            if len(output) >= _CHUNK_ROWS:
                yield pl.DataFrame(
                    output, infer_schema_length=None, schema_overrides=_SCHEMA_OVERRIDES
                ).select(columns)
                output = []
        for match in batch:
            prior.apply_match(
                match,
                batch_deliveries.get(match["match_id"], []),
                batch_facts[match["match_id"]],
            )
    if output:
        yield pl.DataFrame(
            output, infer_schema_length=None, schema_overrides=_SCHEMA_OVERRIDES
        ).select(columns)


def build_features(matches: pl.DataFrame, deliveries: pl.DataFrame) -> pl.DataFrame:
    """Build one point-in-time feature row per delivery, chronologically."""
    chunks = list(_feature_chunks(matches, deliveries))
    columns = KEY_COLUMNS + FEATURE_COLUMNS + LABEL_COLUMNS
    if chunks:
        frame = pl.concat(chunks, how="vertical")
    else:
        frame = pl.DataFrame({column: [] for column in columns})
    if frame.height != deliveries.height:
        raise FeatureValidationError(
            f"feature rows {frame.height} != deliveries {deliveries.height}"
        )
    if frame["delivery_id"].n_unique() != frame.height:
        raise FeatureValidationError("features contain duplicate delivery_id values")
    return frame


def _m14_coverage(lazy: pl.LazyFrame) -> dict[str, float]:
    """Delivery-weighted known-rates for the M14 families (built rows)."""
    row = (
        lazy.select(
            pl.col("rem_bat_xi_known").mean().alias("rem_bat_xi_known_rate"),
            pl.col("rem_bowl_xi_known").mean().alias("rem_bowl_xi_known_rate"),
            pl.col("venue_altitude_known").mean().alias("venue_altitude_known_rate"),
            pl.col("age_batter_known").mean().alias("age_batter_known_rate"),
            pl.col("age_bowler_known").mean().alias("age_bowler_known_rate"),
            (pl.col("attr_bowler_bowling_type") != "unknown")
            .mean()
            .alias("attr_bowler_type_known_rate"),
            (pl.col("attr_batter_batting_hand") != "unknown")
            .mean()
            .alias("attr_batter_hand_known_rate"),
        )
        .collect()
        .row(0, named=True)
    )
    return {key: float(value) for key, value in row.items()}


def build_features_from_parquet(
    input_dir: str | Path = "data/processed",
    output_dir: str | Path = "data/processed",
    before_date: date | None = None,
) -> dict[str, Any]:
    """Read canonical Parquet tables and write features plus a build report.

    Streams feature chunks to part files and sinks them into one Parquet so
    the pooled build never holds every feature row in memory at once.
    ``before_date`` filters matches/deliveries in the scan (predicate
    pushdown): with ``before_date=date(2026, 1, 1)`` the sealed 2026
    season is never loaded into the feature build at all. The default
    (None) preserves the legacy full build; every training/serving load
    filters 2026 out regardless.
    """
    import shutil

    input_path, output_path = Path(input_dir), Path(output_dir)
    matches_scan = pl.scan_parquet(input_path / "matches.parquet")
    if before_date is not None:
        matches_scan = matches_scan.filter(pl.col("match_date") < before_date)
    matches = matches_scan.collect()
    # Only the columns the feature builder reads (multi-day scale:
    # 5.6M deliveries; full-width read OOMs the VM).
    # Dictionary-encode strings and narrow ints: at multi-day scale
    # (5.6M deliveries) the plain frame plus sort copy OOMs the VM.
    # Categorical match_id still groups contiguously when sorted.
    deliveries_scan = pl.scan_parquet(input_path / "deliveries.parquet")
    if before_date is not None and "match_date" in deliveries_scan.collect_schema().names():
        deliveries_scan = deliveries_scan.filter(pl.col("match_date") < before_date)
    deliveries = (
        deliveries_scan.select(sorted(_REQUIRED_DELIVERY_COLUMNS))
        .with_columns(
            pl.col(pl.String).cast(pl.Categorical),
            pl.col(pl.Int64).cast(pl.Int32),
        )
        .collect()
    )
    output_path.mkdir(parents=True, exist_ok=True)
    parts_dir = output_path / ".features_parts"
    if parts_dir.exists():
        shutil.rmtree(parts_dir)
    parts_dir.mkdir(parents=True)
    rows = 0
    expected_rows = deliveries.height
    chunks = _feature_chunks(matches, deliveries)
    del deliveries
    try:
        for i, chunk in enumerate(chunks):
            chunk.write_parquet(parts_dir / f"part-{i:05d}.parquet", compression="zstd")
            rows += chunk.height
        if rows != expected_rows:
            raise FeatureValidationError(f"feature rows {rows} != deliveries {expected_rows}")
        lazy = pl.scan_parquet(str(parts_dir / "*.parquet"))
        lazy.sink_parquet(output_path / "features.parquet", compression="zstd")
        null_counts = lazy.select(FEATURE_COLUMNS).null_count().collect().row(0, named=True)
        date_bounds = lazy.select(
            pl.col("match_date").min().alias("date_min"),
            pl.col("match_date").max().alias("date_max"),
        ).collect()
        m14_coverage = _m14_coverage(lazy) if rows else {}
        competitions = (
            lazy.group_by("competition_id")
            .agg(pl.len().alias("deliveries"), pl.col("match_id").n_unique().alias("matches"))
            .sort("competition_id")
            .collect()
        )
    finally:
        shutil.rmtree(parts_dir, ignore_errors=True)
    report: dict[str, Any] = {
        "rows": rows,
        "matches": matches.height,
        "feature_columns": len(FEATURE_COLUMNS),
        "label_columns": len(LABEL_COLUMNS),
        "date_min": str(date_bounds["date_min"][0]) if rows else None,
        "date_max": str(date_bounds["date_max"][0]) if rows else None,
        "competitions": {
            row["competition_id"]: {
                "deliveries": row["deliveries"],
                "matches": row["matches"],
            }
            for row in competitions.iter_rows(named=True)
        },
        "feature_null_counts": {column: count for column, count in null_counts.items() if count},
        "before_date": str(before_date) if before_date else None,
        "m14_coverage": m14_coverage,
        "output": str(output_path / "features.parquet"),
    }
    (output_path / "features_build_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    return report
