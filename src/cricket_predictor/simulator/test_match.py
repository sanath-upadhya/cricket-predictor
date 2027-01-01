"""Multi-innings Test/first-class match simulator (Milestones 13-14).

Milestone 14 adds an optional draw-recalibration ``DrawPolicy``
(censoring-aware latent available balls, stochastic declaration hazard
on forecast time with captain frailty, shrunk logistic follow-on,
latent match dispersion; see the M14 section below). Without a policy
the simulator reproduces the Milestone 13 behaviour described here.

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

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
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
from cricket_predictor.simulator.particle_filter import adjust_probabilities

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
    # Milestone 14: per-team XI (first 11) and whether it is the actual
    # XI (True) or a squad estimate (False); match date for age.
    batting_xis: tuple[tuple[str, ...], tuple[str, ...]] | None = None
    bowling_xis: tuple[tuple[str, ...], tuple[str, ...]] | None = None
    xi_known: tuple[bool, bool] = (True, True)
    match_date: str | None = None

    def __post_init__(self) -> None:
        if self.scheduled_days is None:
            self.scheduled_days = scheduled_days_of(self.competition) or 5
        for order in self.batting_orders:
            if len(order) < 2 or len(set(order)) != len(order):
                raise ValueError("batting orders must contain unique player IDs")
        for pool in self.bowling_pools:
            if len(pool) < 2 or len(set(pool)) != len(pool):
                raise ValueError("bowling pools must contain unique player IDs")
        if self.batting_xis is None:
            self.batting_xis = tuple(order[:11] for order in self.batting_orders)  # type: ignore[assignment]
        if self.bowling_xis is None:
            self.bowling_xis = tuple(pool[:11] for pool in self.bowling_pools)  # type: ignore[assignment]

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


# ---------------------------------------------------------------------------
# Milestone 14 draw recalibration.
#
# The M13 simulator under-predicted draws early in a match (mean P(draw)
# at start 0.03 Tests / 0.23 FC vs pre-2025 rates 0.20 / 0.37). The
# design audit (artifacts/milestone-14/audit-draw/DESIGN.md) ranked the
# mechanisms: (M1) the lost-time distribution was truncated at one day
# by construction, (M2) no match-level dispersion, (M3) deterministic
# declarations timed with perfect foresight of the sampled clock, and
# (M4) a pooled all-era follow-on rate. The classes below implement the
# mechanistic fixes, all fitted pre-2025 only (2026 sealed; every fit
# asserts its cutoff year is at most 2024):
#
# - ``LatentAvailableBalls``: censoring-aware mixture for total
#   available legal balls, fitted on *all* matches. A draw whose final
#   innings is incomplete on the last scheduled day reveals expiry
#   (exact observation A = balls bowled); a result/tie right-censors A
#   (A >= balls bowled). This replaces the truncated final-day sample.
# - ``DeclarationHazard``: stochastic per-over declaration hazard on
#   the captain's information set (scheduled time + forecast of
#   remaining available time, never the realised future sample), with
#   a per-simulation captain frailty.
# - ``FollowOnModel``: shrunk (penalised) logistic enforcement model.
# - ``LatentDispersion``: per-simulation scoring/wicket factors through
#   the frozen TEST particle-filter loadings, at simulator-calibrated
#   scales (distinct from the next-ball PF prior scales).
#
# ``DrawPolicy`` bundles the pieces; ``simulate_test_match(policy=...)``
# uses it, and ``policy=None`` reproduces M13 behaviour exactly
# (legacy time-budget samples, deterministic declarations, bucket
# follow-on rates, no dispersion) for paired baseline runs.
# ---------------------------------------------------------------------------


def _norm_cdf(x: np.ndarray) -> np.ndarray:
    """Standard normal CDF (Abramowitz-Stegun 7.1.26, |err| < 1e-6)."""
    x = np.asarray(x, dtype=np.float64)
    sign = np.sign(x)
    ax = np.abs(x) / math.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = t * (
        0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))
    )
    erf = 1.0 - poly * np.exp(-ax * ax)
    return 0.5 * (1.0 + sign * erf)


def _norm_pdf(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * np.asarray(x, dtype=np.float64) ** 2) / math.sqrt(2.0 * math.pi)


@dataclass
class LatentAvailableBalls:
    """Mixture-of-normals latent total available legal balls A.

    Parameterised on lost balls L = scheduled budget - A (components
    ordered by mean lost: mostly-full first, rain-hit last). A may
    exceed the 90-over/day budget (96-over FC days, fast over rates)
    and may fall far below it (washouts) -- the tail the M13 truncated
    sample excluded by construction.
    """

    scheduled_days: int
    weights: tuple[float, ...]
    lost_means: tuple[float, ...]
    lost_sds: tuple[float, ...]
    source: str = "censored mixture fit, pre-2025"
    fit_max_year: int = 2024
    n_matches: int = 0
    n_exact: int = 0

    @property
    def budget(self) -> int:
        return self.scheduled_days * LEGAL_BALLS_PER_DAY

    def _available_components(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        weights = np.asarray(self.weights, dtype=np.float64)
        weights = weights / weights.sum()
        means = self.budget - np.asarray(self.lost_means, dtype=np.float64)
        sds = np.asarray(self.lost_sds, dtype=np.float64)
        return weights, means, sds

    def cdf_available(self, balls: np.ndarray | float) -> np.ndarray:
        """P(A <= balls)."""
        weights, means, sds = self._available_components()
        x = np.asarray(balls, dtype=np.float64)
        out = np.zeros(np.broadcast_shapes(x.shape, ()))
        for w, mu, sd in zip(weights, means, sds, strict=True):
            out = out + w * _norm_cdf((x - mu) / sd)
        return out

    def survival_available(self, balls: np.ndarray | float) -> np.ndarray:
        """P(A >= balls) (continuous mixture: 1 - CDF)."""
        return 1.0 - self.cdf_available(balls)

    def pdf_available(self, balls: np.ndarray | float) -> np.ndarray:
        weights, means, sds = self._available_components()
        x = np.asarray(balls, dtype=np.float64)
        out = np.zeros(np.broadcast_shapes(x.shape, ()))
        for w, mu, sd in zip(weights, means, sds, strict=True):
            out = out + w * _norm_pdf((x - mu) / sd) / sd
        return out

    def quantile_available(self, u: np.ndarray) -> np.ndarray:
        """Inverse CDF by bisection (vectorised; n is at most ~1000s)."""
        u = np.clip(np.asarray(u, dtype=np.float64), 1e-9, 1.0 - 1e-9)
        lo = np.full(u.shape, -600.0)
        hi = np.full(u.shape, float(self.budget + 900))
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            below = self.cdf_available(mid) < u
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        return 0.5 * (lo + hi)

    def sample_available(
        self,
        rng: np.random.Generator,
        n: int,
        *,
        condition_on: int = 0,
        stratified: bool = True,
    ) -> np.ndarray:
        """Sample A, optionally conditional on A >= ``condition_on``.

        Mid-match entry conditions on balls already bowled through the
        truncated posterior (component weights and within-component
        truncation both update), replacing the M13
        resample-until-available>=bowled rule on a truncated sample.
        Stratified uniforms cut Monte Carlo variance of the draw tail.
        """
        u = (rng.permutation(n) + rng.random(n)) / n if stratified else rng.random(n)
        floor_cdf = float(self.cdf_available(float(condition_on))) if condition_on > 0 else 0.0
        available = self.quantile_available(floor_cdf + u * (1.0 - floor_cdf))
        return np.maximum(np.rint(available), condition_on).astype(np.int64)

    def sample_lost(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Posterior-predictive lost-balls samples (bundle table form)."""
        return (self.budget - self.sample_available(rng, n, stratified=False)).astype(np.int64)

    def expected_remaining(self, bowled: np.ndarray | float) -> np.ndarray:
        """E[A - bowled | A >= bowled]: the captain's time forecast."""
        weights, means, sds = self._available_components()
        b = np.asarray(bowled, dtype=np.float64)
        numer = np.zeros(np.broadcast_shapes(b.shape, ()))
        denom = np.zeros(np.broadcast_shapes(b.shape, ()))
        for w, mu, sd in zip(weights, means, sds, strict=True):
            z = (b - mu) / sd
            survival = 1.0 - _norm_cdf(z)
            numer = numer + w * (sd * _norm_pdf(z) + (mu - b) * survival)
            denom = denom + w * survival
        return numer / np.maximum(denom, 1e-12)

    def prob_remaining_below(self, bowled: float, remaining: float) -> float:
        """P(A - bowled < remaining | A >= bowled)."""
        denom = float(self.survival_available(float(bowled)))
        if denom <= 0:
            return 1.0
        numer = float(self.cdf_available(float(bowled + remaining))) - float(
            self.cdf_available(float(bowled))
        )
        return float(np.clip(numer / denom, 0.0, 1.0))

    def to_dict(self) -> dict[str, Any]:
        return {
            "scheduled_days": self.scheduled_days,
            "weights": list(self.weights),
            "lost_means": list(self.lost_means),
            "lost_sds": list(self.lost_sds),
            "source": self.source,
            "fit_max_year": self.fit_max_year,
            "n_matches": self.n_matches,
            "n_exact": self.n_exact,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> LatentAvailableBalls:
        return cls(
            scheduled_days=int(payload["scheduled_days"]),
            weights=tuple(float(v) for v in payload["weights"]),
            lost_means=tuple(float(v) for v in payload["lost_means"]),
            lost_sds=tuple(float(v) for v in payload["lost_sds"]),
            source=str(payload.get("source", "censored mixture fit, pre-2025")),
            fit_max_year=int(payload.get("fit_max_year", 2024)),
            n_matches=int(payload.get("n_matches", 0)),
            n_exact=int(payload.get("n_exact", 0)),
        )


def _assert_fit_year(max_match_date_year: int) -> None:
    if max_match_date_year >= 2026:
        raise ValueError("2026 is sealed; fit cutoff must be <= 2024 (pre-2025 fit)")
    if max_match_date_year > 2024:
        raise ValueError("draw-recalibration fits use pre-2025 data only (cutoff <= 2024)")


def _match_time_observations(
    matches: pl.DataFrame,
    deliveries: pl.DataFrame,
    *,
    max_match_date_year: int,
) -> dict[str, dict[str, np.ndarray]]:
    """Per-competition (balls bowled, exact-expiry flag, year).

    Exact: draw, final innings incomplete (wickets < 10), and the match
    reached its final scheduled day (``len(dates)`` >= scheduled days).
    Everything else (results, ties, abandoned/agreed draws short of the
    final day) right-censors A at balls bowled. Scans push the
    ``match_date < 2026-01-01`` predicate so sealed rows never
    materialise, then filter to the fit cutoff.
    """
    _assert_fit_year(max_match_date_year)
    totals = (
        deliveries.filter(
            (pl.col("match_date") < pl.date(2026, 1, 1))
            & (pl.col("match_date").dt.year() <= max_match_date_year)
        )
        .group_by(["match_id", "competition_id"])
        .agg(pl.col("is_legal_delivery").sum().alias("legal_balls"))
    )
    innings = (
        deliveries.filter(
            (pl.col("match_date") < pl.date(2026, 1, 1))
            & (pl.col("match_date").dt.year() <= max_match_date_year)
        )
        .group_by(["match_id", "innings_index"])
        .agg(pl.col("wicket_count").sum().alias("wickets"))
        .sort(["match_id", "innings_index"])
        .group_by("match_id", maintain_order=True)
        .last()
        .select("match_id", pl.col("wickets").alias("final_wickets"))
    )
    frame = matches.filter(
        (pl.col("match_date") < pl.date(2026, 1, 1))
        & (pl.col("match_date").dt.year() <= max_match_date_year)
    )
    columns = ["match_id", "competition_id", "match_date"]
    if "outcome_result" in frame.columns:
        columns.append("outcome_result")
    if "dates" in frame.columns:
        columns.append("dates")
    # Bundle tables may carry categorical match_id/competition_id
    # (deliveries) vs string (matches); normalise join keys to string.
    frame = frame.select(columns).with_columns(
        pl.col("match_id").cast(pl.String), pl.col("competition_id").cast(pl.String)
    )
    totals = totals.with_columns(
        pl.col("match_id").cast(pl.String), pl.col("competition_id").cast(pl.String)
    )
    innings = innings.with_columns(pl.col("match_id").cast(pl.String))
    frame = frame.join(totals, on=["match_id", "competition_id"], how="inner")
    frame = frame.join(innings, on="match_id", how="left")
    out: dict[str, dict[str, np.ndarray]] = {}
    for competition, days in (("test", 5), ("fc", 4)):
        sub = frame.filter(pl.col("competition_id") == competition)
        if sub.height == 0:
            continue
        is_draw = (
            (sub["outcome_result"] == "draw").fill_null(False).to_numpy()
            if "outcome_result" in sub.columns
            else np.zeros(sub.height, dtype=bool)
        )
        n_dates = (
            sub["dates"].list.len().to_numpy()
            if "dates" in sub.columns
            else np.full(sub.height, days)
        )
        exact = is_draw & (sub["final_wickets"].fill_null(10).to_numpy() < 10) & (n_dates >= days)
        out[competition] = {
            "balls": sub["legal_balls"].to_numpy().astype(np.float64),
            "exact": exact,
            "year": sub["match_date"].dt.year().to_numpy().astype(np.float64),
        }
    return out


def _era_weights(year: np.ndarray, era: str, max_year: int) -> tuple[np.ndarray, np.ndarray]:
    """(keep mask, sample weights) for a predeclared era scheme."""
    if era == "all":
        return np.ones(len(year), dtype=bool), np.ones(len(year))
    if era == "ge2010":
        return year >= 2010, np.ones(len(year))
    if era == "ge2015":
        return year >= 2015, np.ones(len(year))
    if era == "hl8":
        return np.ones(len(year), dtype=bool), 0.5 ** ((max_year - year) / 8.0)
    raise ValueError(f"unknown era scheme {era!r}")


def _mixture_params(
    theta: np.ndarray, n_components: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if n_components == 1:
        return np.array([1.0]), np.array([theta[0]]), np.array([np.exp(theta[1])])
    if n_components == 2:
        logit_w, mu1, log_sd1, log_dmu, log_sd2 = theta
        w = 1.0 / (1.0 + np.exp(-logit_w))
        return (
            np.array([w, 1.0 - w]),
            np.array([mu1, mu1 + np.exp(log_dmu)]),
            np.exp(np.array([log_sd1, log_sd2])),
        )
    if n_components == 3:
        a, b, mu1, log_sd1, log_dmu1, log_sd2, log_dmu2, log_sd3 = theta
        exp_ab = np.exp(np.array([0.0, a, b]))
        return (
            exp_ab / exp_ab.sum(),
            np.array([mu1, mu1 + np.exp(log_dmu1), mu1 + np.exp(log_dmu1) + np.exp(log_dmu2)]),
            np.exp(np.array([log_sd1, log_sd2, log_sd3])),
        )
    raise ValueError("n_components must be 1, 2 or 3")


def _censored_mixture_nll(
    theta: np.ndarray,
    *,
    budget: int,
    balls: np.ndarray,
    exact: np.ndarray,
    weights: np.ndarray,
    n_components: int,
) -> float:
    comp_w, lost_means, lost_sds = _mixture_params(theta, n_components)
    if np.any(lost_sds < 25) or np.any(lost_sds > 1000):
        return 1e12
    if np.any(lost_means < -300) or np.any(lost_means > budget):
        return 1e12
    lost = budget - balls
    pdf = np.zeros(len(balls))
    cdf = np.zeros(len(balls))  # P(lost <= budget - balls) = P(A >= balls)
    for w, mu, sd in zip(comp_w, lost_means, lost_sds, strict=True):
        pdf = pdf + w * _norm_pdf((lost - mu) / sd) / sd
        cdf = cdf + w * _norm_cdf((lost - mu) / sd)
    loglik = np.where(
        exact,
        np.log(np.maximum(pdf, 1e-300)),
        np.log(np.maximum(cdf, 1e-300)),
    )
    return float(-np.sum(weights * loglik))


def fit_latent_available_balls(
    matches: pl.DataFrame,
    deliveries: pl.DataFrame,
    *,
    max_match_date_year: int = 2024,
    era_by_days: dict[int, str] | None = None,
    n_components: int = 2,
) -> dict[int, LatentAvailableBalls]:
    """Censored-mixture fit of latent available balls, per scheduled days.

    Era schemes were selected on 2024 censored log-likelihood with fits
    on <=2023 (see artifacts/milestone-14/draw/): two components beat
    one decisively and match three within noise; half-life-8y weighting
    for Tests, >=2015 for first-class. Defaults encode that selection;
    the shipped fit refits the selected specification on <=2024.
    """
    from scipy.optimize import minimize

    era_by_days = era_by_days or {5: "hl8", 4: "ge2015"}
    observations = _match_time_observations(
        matches, deliveries, max_match_date_year=max_match_date_year
    )
    inits = {
        1: [[300.0, math.log(300.0)]],
        2: [
            [1.0, 200.0, math.log(150.0), math.log(700.0), math.log(400.0)],
            [0.0, 100.0, math.log(200.0), math.log(1000.0), math.log(500.0)],
            [2.0, 300.0, math.log(120.0), math.log(500.0), math.log(300.0)],
        ],
        3: [
            [
                0.0,
                0.0,
                150.0,
                math.log(120.0),
                math.log(400.0),
                math.log(250.0),
                math.log(700.0),
                math.log(400.0),
            ]
        ],
    }[n_components]
    out: dict[int, LatentAvailableBalls] = {}
    for competition, days in (("test", 5), ("fc", 4)):
        if competition not in observations:
            continue
        obs = observations[competition]
        era = era_by_days.get(days, "all")
        keep, weights = _era_weights(obs["year"], era, max_match_date_year)
        balls, exact, weights = obs["balls"][keep], obs["exact"][keep], weights[keep]
        budget = days * LEGAL_BALLS_PER_DAY
        best = None
        for x0 in inits:
            result = minimize(
                lambda theta, budget=budget, balls=balls, exact=exact, weights=weights: (
                    _censored_mixture_nll(
                        theta,
                        budget=budget,
                        balls=balls,
                        exact=exact,
                        weights=weights,
                        n_components=n_components,
                    )
                ),
                np.asarray(x0, dtype=np.float64),
                method="Nelder-Mead",
                options={"maxiter": 4000, "xatol": 1e-4, "fatol": 1e-4},
            )
            if best is None or result.fun < best.fun:
                best = result
        comp_w, lost_means, lost_sds = _mixture_params(best.x, n_components)
        out[days] = LatentAvailableBalls(
            scheduled_days=days,
            weights=tuple(float(v) for v in comp_w),
            lost_means=tuple(float(v) for v in lost_means),
            lost_sds=tuple(float(v) for v in lost_sds),
            source=(
                f"censored {n_components}-component mixture, era={era}, fit <={max_match_date_year}"
            ),
            fit_max_year=max_match_date_year,
            n_matches=int(len(balls)),
            n_exact=int(exact.sum()),
        )
    return out


def censored_time_log_likelihood(
    model: LatentAvailableBalls,
    matches: pl.DataFrame,
    deliveries: pl.DataFrame,
    *,
    year: int,
) -> dict[str, float]:
    """Mean censored log-likelihood on one held-out year (selection)."""
    if year >= 2026:
        raise ValueError("2026 is sealed")
    observations = _match_time_observations(matches, deliveries, max_match_date_year=year)
    competition = "test" if model.scheduled_days == 5 else "fc"
    obs = observations[competition]
    keep = obs["year"] == year
    balls, exact = obs["balls"][keep], obs["exact"][keep]
    loglik = np.where(
        exact,
        np.log(np.maximum(model.pdf_available(balls), 1e-300)),
        np.log(np.maximum(model.survival_available(balls), 1e-300)),
    )
    return {
        "mean_log_likelihood": float(np.mean(loglik)) if len(balls) else float("nan"),
        "n": int(len(balls)),
        "n_exact": int(exact.sum()),
    }


DECLARATION_FEATURES = (
    "innings2",
    "innings3",
    "fc",
    "fc_innings3",
    "lead100",
    "lead100_sq",
    "hinge_lead250",
    "score100_innings1",
    "wickets",
    "wickets_ge7",
    "forecast_rem50",
    "log_forecast_rem",
    "lead100_x_forecast_rem50",
    "chase_rate",
    "hinge_chase4",
    "scheduled_rem50",
    "era",
    "follow_on_innings3",
    "innings_balls100",
)


def _declaration_feature_matrix(
    *,
    innings: np.ndarray,
    lead: np.ndarray,
    score: np.ndarray,
    wickets: np.ndarray,
    forecast_rem_overs: np.ndarray,
    scheduled_rem_overs: np.ndarray,
    is_fc: np.ndarray,
    follow_on: np.ndarray,
    year: np.ndarray,
    innings_legal: np.ndarray,
) -> np.ndarray:
    """Shared train/simulate declaration-hazard features.

    ``forecast_rem_overs`` is E[remaining available overs | balls
    bowled] from the latent time model -- the captain's information
    set. The realised sampled expiry is never an input (M13's
    deterministic rule used it: perfect foresight).
    """
    innings = np.asarray(innings, dtype=np.float64)
    lead = np.asarray(lead, dtype=np.float64)
    score = np.asarray(score, dtype=np.float64)
    wickets = np.asarray(wickets, dtype=np.float64)
    rem = np.clip(np.asarray(forecast_rem_overs, dtype=np.float64), 0.0, 500.0)
    sched_rem = np.clip(np.asarray(scheduled_rem_overs, dtype=np.float64), 0.0, 500.0)
    is_fc = np.asarray(is_fc, dtype=np.float64)
    lead100 = np.clip(lead / 100.0, -5.0, 7.0)
    chase_rate = np.clip((lead + 1.0) / np.maximum(rem, 1.0), -2.0, 12.0)
    columns = [
        (innings == 2).astype(np.float64),
        (innings == 3).astype(np.float64),
        is_fc,
        is_fc * (innings == 3),
        lead100,
        np.clip(lead100, 0.0, 7.0) ** 2 / 4.0,
        np.maximum(lead - 250.0, 0.0) / 100.0,
        np.where(innings == 1, score / 100.0, 0.0),
        wickets,
        (wickets >= 7).astype(np.float64),
        rem / 50.0,
        np.log1p(rem) / 4.0,
        lead100 * rem / 50.0,
        chase_rate / 2.0,
        np.maximum(chase_rate - 4.0, 0.0),
        sched_rem / 50.0,
        (np.asarray(year, dtype=np.float64) - 2015.0) / 10.0,
        np.asarray(follow_on, dtype=np.float64) * (innings == 3),
        np.asarray(innings_legal, dtype=np.float64) / 100.0,
    ]
    return np.column_stack(columns)


@dataclass
class DeclarationHazard:
    """Stochastic per-over declaration hazard (penalised logistic).

    Fitted on the pre-2025 over-boundary panel (innings 1-3; label =
    declared at/after this boundary, innings ending all-out or by time
    expiry are competing-risk zeros). Declared innings are inferred
    (innings ends wickets < 10 with a next innings to follow), as the
    ingest does not persist the declared flag. ``frailty_sd`` is the
    per-simulation captain random-intercept SD on the logit scale,
    sampled once per team per simulation.
    """

    intercept: float
    coefficients: tuple[float, ...]
    frailty_sd: float = 0.75
    fit_max_year: int = 2024
    n_boundaries: int = 0
    n_declarations: int = 0

    def probabilities(self, features: np.ndarray, frailty: np.ndarray | float = 0.0) -> np.ndarray:
        logit = self.intercept + features @ np.asarray(self.coefficients) + frailty
        return 1.0 / (1.0 + np.exp(-np.clip(logit, -35.0, 35.0)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "intercept": self.intercept,
            "coefficients": list(self.coefficients),
            "features": list(DECLARATION_FEATURES),
            "frailty_sd": self.frailty_sd,
            "fit_max_year": self.fit_max_year,
            "n_boundaries": self.n_boundaries,
            "n_declarations": self.n_declarations,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> DeclarationHazard:
        if tuple(payload.get("features", DECLARATION_FEATURES)) != DECLARATION_FEATURES:
            raise ValueError("declaration hazard feature order mismatch")
        return cls(
            intercept=float(payload["intercept"]),
            coefficients=tuple(float(v) for v in payload["coefficients"]),
            frailty_sd=float(payload.get("frailty_sd", 0.75)),
            fit_max_year=int(payload.get("fit_max_year", 2024)),
            n_boundaries=int(payload.get("n_boundaries", 0)),
            n_declarations=int(payload.get("n_declarations", 0)),
        )


FOLLOW_ON_FEATURES = (
    "deficit100",
    "hinge_deficit250",
    "forecast_rem50",
    "scheduled_rem50",
    "innings2_legal100",
    "fc",
    "era",
    "deficit100_x_forecast_rem50",
)


def _follow_on_feature_matrix(
    *,
    deficit: np.ndarray,
    forecast_rem_overs: np.ndarray,
    scheduled_rem_overs: np.ndarray,
    innings2_legal: np.ndarray,
    is_fc: np.ndarray,
    year: np.ndarray,
) -> np.ndarray:
    deficit = np.asarray(deficit, dtype=np.float64)
    rem = np.clip(np.asarray(forecast_rem_overs, dtype=np.float64), 0.0, 500.0)
    deficit100 = np.clip(deficit / 100.0, 0.0, 8.0)
    return np.column_stack(
        [
            deficit100,
            np.maximum(deficit - 250.0, 0.0) / 100.0,
            rem / 50.0,
            np.clip(np.asarray(scheduled_rem_overs, dtype=np.float64), 0.0, 500.0) / 50.0,
            np.asarray(innings2_legal, dtype=np.float64) / 100.0,
            np.asarray(is_fc, dtype=np.float64),
            (np.asarray(year, dtype=np.float64) - 2015.0) / 10.0,
            deficit100 * rem / 50.0,
        ]
    )


@dataclass
class FollowOnModel:
    """Shrunk logistic follow-on enforcement model (partial pooling).

    One penalised logistic regression over Tests+FC with a competition
    intercept shift (shrunk by the penalty), replacing the pooled
    all-era deficit buckets. Features: deficit, forecast/scheduled
    time remaining at the decision, innings-2 legal balls (bowler
    workload/rest proxy), competition, era.
    """

    intercept: float
    coefficients: tuple[float, ...]
    fit_max_year: int = 2024
    n_eligible: int = 0
    n_enforced: int = 0

    def probability(self, features: np.ndarray) -> np.ndarray:
        logit = self.intercept + features @ np.asarray(self.coefficients)
        return 1.0 / (1.0 + np.exp(-np.clip(logit, -35.0, 35.0)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "intercept": self.intercept,
            "coefficients": list(self.coefficients),
            "features": list(FOLLOW_ON_FEATURES),
            "fit_max_year": self.fit_max_year,
            "n_eligible": self.n_eligible,
            "n_enforced": self.n_enforced,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> FollowOnModel:
        if tuple(payload.get("features", FOLLOW_ON_FEATURES)) != FOLLOW_ON_FEATURES:
            raise ValueError("follow-on feature order mismatch")
        return cls(
            intercept=float(payload["intercept"]),
            coefficients=tuple(float(v) for v in payload["coefficients"]),
            fit_max_year=int(payload.get("fit_max_year", 2024)),
            n_eligible=int(payload.get("n_eligible", 0)),
            n_enforced=int(payload.get("n_enforced", 0)),
        )


@dataclass
class LatentDispersion:
    """Match-level latent environment dispersion for the simulator.

    Per simulation, correlated (scoring, wicket) factors are sampled
    once and applied through the frozen TEST particle-filter loadings
    (``adjust_probabilities``). Scales are simulator-calibrated --
    a multiplier on the PF next-ball prior SDs (0.03 / 0.12), selected
    on the 2024 inner replay -- because next-ball shrinkage-optimal
    scales under-disperse 5-day outcomes (flat-pitch tail). Drift
    terms default to zero: innings-number mean effects are already in
    the ball model, so a latent drift would double-count them.
    """

    scoring_sd: float = 0.06
    wicket_sd: float = 0.24
    correlation: float = -0.4
    scoring_drift_per_innings: float = 0.0
    wicket_drift_per_innings: float = 0.0
    multiplier: float = 2.0
    # Mean shifts (moment-matched on the 2024 inner replay innings
    # totals: simulated innings were systematically short, consistent
    # with too-fresh/concentrated bowling allocation; a positive
    # scoring mean lengthens innings through the frozen loadings).
    scoring_mean: float = 0.0
    wicket_mean: float = 0.0

    @classmethod
    def from_multiplier(
        cls, multiplier: float, correlation: float = -0.4, scoring_mean: float = 0.0
    ) -> LatentDispersion:
        return cls(
            scoring_sd=0.03 * multiplier,
            wicket_sd=0.12 * multiplier,
            correlation=correlation,
            multiplier=multiplier,
            scoring_mean=scoring_mean,
        )

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Antithetic factor pairs (variance reduction, paired runs)."""
        half = (n + 1) // 2
        z = rng.standard_normal((half, 2))
        scoring = self.scoring_sd * z[:, 0]
        wicket = self.wicket_sd * (
            self.correlation * z[:, 0] + math.sqrt(max(1.0 - self.correlation**2, 0.0)) * z[:, 1]
        )
        factors = np.column_stack([scoring, wicket])
        mean = np.array([self.scoring_mean, self.wicket_mean])
        return np.vstack([mean + factors, mean - factors])[:n]

    def to_dict(self) -> dict[str, Any]:
        return {
            "scoring_sd": self.scoring_sd,
            "wicket_sd": self.wicket_sd,
            "correlation": self.correlation,
            "scoring_drift_per_innings": self.scoring_drift_per_innings,
            "wicket_drift_per_innings": self.wicket_drift_per_innings,
            "multiplier": self.multiplier,
            "scoring_mean": self.scoring_mean,
            "wicket_mean": self.wicket_mean,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> LatentDispersion:
        return cls(
            scoring_sd=float(payload["scoring_sd"]),
            wicket_sd=float(payload["wicket_sd"]),
            correlation=float(payload.get("correlation", -0.4)),
            scoring_drift_per_innings=float(payload.get("scoring_drift_per_innings", 0.0)),
            wicket_drift_per_innings=float(payload.get("wicket_drift_per_innings", 0.0)),
            multiplier=float(payload.get("multiplier", 1.0)),
            scoring_mean=float(payload.get("scoring_mean", 0.0)),
            wicket_mean=float(payload.get("wicket_mean", 0.0)),
        )


@dataclass
class DrawPolicy:
    """Milestone 14 draw-recalibration policy bundle.

    Any component left ``None`` falls back to M13 behaviour for that
    mechanism, which is how the predeclared ablation variants are
    constructed (A: time only; B: + dispersion; C: + declaration
    hazard and follow-on model).
    """

    time_models: dict[int, LatentAvailableBalls] = field(default_factory=dict)
    declaration: DeclarationHazard | None = None
    follow_on_model: FollowOnModel | None = None
    dispersion: LatentDispersion | None = None
    fit_info: dict[str, Any] = field(default_factory=dict)

    def time_model(self, scheduled_days: int) -> LatentAvailableBalls | None:
        return self.time_models.get(int(scheduled_days))

    def subset(
        self,
        *,
        time: bool = True,
        dispersion: bool = True,
        declaration: bool = True,
        follow_on: bool = True,
    ) -> DrawPolicy:
        return DrawPolicy(
            time_models=dict(self.time_models) if time else {},
            declaration=self.declaration if declaration else None,
            follow_on_model=self.follow_on_model if follow_on else None,
            dispersion=self.dispersion if dispersion else None,
            fit_info=dict(self.fit_info),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "time_models": {str(days): model.to_dict() for days, model in self.time_models.items()},
            "declaration": self.declaration.to_dict() if self.declaration else None,
            "follow_on_model": self.follow_on_model.to_dict() if self.follow_on_model else None,
            "dispersion": self.dispersion.to_dict() if self.dispersion else None,
            "fit_info": self.fit_info,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> DrawPolicy:
        return cls(
            time_models={
                int(days): LatentAvailableBalls.from_dict(model)
                for days, model in payload.get("time_models", {}).items()
            },
            declaration=(
                DeclarationHazard.from_dict(payload["declaration"])
                if payload.get("declaration")
                else None
            ),
            follow_on_model=(
                FollowOnModel.from_dict(payload["follow_on_model"])
                if payload.get("follow_on_model")
                else None
            ),
            dispersion=(
                LatentDispersion.from_dict(payload["dispersion"])
                if payload.get("dispersion")
                else None
            ),
            fit_info=dict(payload.get("fit_info", {})),
        )


def load_draw_policy(bundle_dir: str | Path) -> DrawPolicy | None:
    """Load ``state/test_draw_policy.json`` from a bundle, if present.

    Old bundles (v6 and earlier) have no such file and return ``None``,
    which keeps M13 simulator behaviour; new bundles carry the fitted
    M14 tables alongside the legacy time-budget/follow-on tables.
    """
    path = Path(bundle_dir) / "state" / "test_draw_policy.json"
    if not path.is_file():
        return None
    return DrawPolicy.from_dict(json.loads(path.read_text()))


def _innings_context(
    deliveries: pl.DataFrame,
    *,
    max_match_date_year: int,
    min_match_date_year: int | None = None,
) -> pl.DataFrame:
    """Per-innings context: totals, declared inference, lead bases."""
    _assert_fit_year(max_match_date_year)
    frame = deliveries.filter(
        (pl.col("match_date") < pl.date(2026, 1, 1))
        & (pl.col("match_date").dt.year() <= max_match_date_year)
    )
    if min_match_date_year is not None:
        frame = frame.filter(pl.col("match_date").dt.year() >= min_match_date_year)
    # Bundle tables may carry categorical IDs; context rows are built
    # as strings, so normalise before grouping/joining.
    frame = frame.with_columns(
        pl.col("match_id").cast(pl.String),
        pl.col("competition_id").cast(pl.String),
        pl.col("innings_team").cast(pl.String),
    )
    innings = (
        frame.group_by(
            ["match_id", "competition_id", "match_date", "innings_index", "innings_team"]
        )
        .agg(
            pl.col("runs_total").sum().alias("runs"),
            pl.col("wicket_count").sum().alias("wickets"),
            pl.col("is_legal_delivery").sum().alias("legal"),
        )
        .sort(["match_id", "innings_index"])
    )
    rows: list[dict[str, Any]] = []
    by_match: dict[str, list[dict[str, Any]]] = {}
    for row in innings.iter_rows(named=True):
        by_match.setdefault(row["match_id"], []).append(row)
    for match_rows in by_match.values():
        match_rows.sort(key=lambda r: r["innings_index"])
        for i, row in enumerate(match_rows):
            previous = match_rows[:i]
            batting_prev = sum(
                r["runs"] for r in previous if r["innings_team"] == row["innings_team"]
            )
            other_prev = sum(
                r["runs"] for r in previous if r["innings_team"] != row["innings_team"]
            )
            rows.append(
                {
                    "match_id": row["match_id"],
                    "competition_id": row["competition_id"],
                    "match_date": row["match_date"],
                    "innings_index": int(row["innings_index"]),
                    "innings_team": row["innings_team"],
                    "innings_runs": int(row["runs"]),
                    "innings_wickets": int(row["wickets"]),
                    "innings_legal": int(row["legal"]),
                    "declared": bool(i + 1 < len(match_rows) and row["wickets"] < 10),
                    "batting_prev": int(batting_prev),
                    "other_prev": int(other_prev),
                    "match_legal_before": int(sum(r["legal"] for r in previous)),
                    "follow_on": bool(
                        i == 2 and match_rows[1]["innings_team"] == match_rows[2]["innings_team"]
                    ),
                }
            )
    return pl.DataFrame(rows)


def _declaration_panel(
    deliveries: pl.DataFrame,
    *,
    time_models: dict[int, LatentAvailableBalls],
    max_match_date_year: int,
    min_match_date_year: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Over-boundary panel (features, declared label, match year)."""
    context = _innings_context(
        deliveries,
        max_match_date_year=max_match_date_year,
        min_match_date_year=min_match_date_year,
    )
    frame = deliveries.filter(
        (pl.col("match_date") < pl.date(2026, 1, 1))
        & (pl.col("match_date").dt.year() <= max_match_date_year)
        & (pl.col("innings_index") <= 3)
        & pl.col("is_legal_delivery")
    )
    if min_match_date_year is not None:
        frame = frame.filter(pl.col("match_date").dt.year() >= min_match_date_year)
    frame = frame.with_columns(
        (pl.col("legal_balls_before_in_innings") + 1).alias("legal_after"),
        (pl.col("score_before") + pl.col("runs_total")).alias("score_after"),
        (pl.col("wickets_before") + pl.col("wicket_count")).alias("wickets_after"),
    ).filter((pl.col("legal_after") % 6 == 0) & (pl.col("wickets_after") < 10))
    frame = frame.with_columns(
        pl.col("match_id").cast(pl.String),
        pl.col("competition_id").cast(pl.String),
        pl.col("innings_team").cast(pl.String),
    )
    frame = frame.join(
        context,
        on=["match_id", "competition_id", "match_date", "innings_index", "innings_team"],
        how="inner",
    )
    if frame.height == 0:
        return np.zeros((0, len(DECLARATION_FEATURES))), np.zeros(0), np.zeros(0)
    is_fc = (frame["competition_id"] == "fc").to_numpy()
    days = np.where(is_fc, 4, 5)
    bowled = (frame["match_legal_before"] + frame["legal_after"]).to_numpy().astype(np.float64)
    forecast_rem = np.zeros(frame.height)
    for day_value in (4, 5):
        mask = days == day_value
        if mask.any() and day_value in time_models:
            forecast_rem[mask] = time_models[day_value].expected_remaining(bowled[mask]) / 6.0
    budget = days * LEGAL_BALLS_PER_DAY
    features = _declaration_feature_matrix(
        innings=frame["innings_index"].to_numpy().astype(np.float64),
        lead=(frame["batting_prev"] + frame["score_after"] - frame["other_prev"])
        .to_numpy()
        .astype(np.float64),
        score=frame["score_after"].to_numpy().astype(np.float64),
        wickets=frame["wickets_after"].to_numpy().astype(np.float64),
        forecast_rem_overs=forecast_rem,
        scheduled_rem_overs=np.maximum(budget - bowled, 0) / 6.0,
        is_fc=is_fc.astype(np.float64),
        follow_on=frame["follow_on"].to_numpy().astype(np.float64),
        year=frame["match_date"].dt.year().to_numpy().astype(np.float64),
        innings_legal=frame["legal_after"].to_numpy().astype(np.float64),
    )
    last_boundary = (frame["innings_legal"] // 6 * 6).to_numpy()
    label = (
        frame["declared"].to_numpy()
        & (frame["legal_after"].to_numpy() >= last_boundary)
        & (frame["innings_legal"].to_numpy() >= 6)
    ).astype(np.float64)
    return features, label, frame["match_date"].dt.year().to_numpy().astype(np.float64)


def _penalised_logistic(penalty_c: float):
    """LogisticRegression with inverse-strength penalty (sklearn compat)."""
    import inspect

    from sklearn.linear_model import LogisticRegression

    params: dict[str, Any] = {"max_iter": 1000, "solver": "lbfgs"}
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        # scikit-learn >= 1.10 deprecates C in favour of alpha = 1 / C.
        params["alpha"] = 1.0 / penalty_c
    else:
        params["C"] = penalty_c
    return LogisticRegression(**params)


def fit_declaration_hazard(
    deliveries: pl.DataFrame,
    *,
    time_models: dict[int, LatentAvailableBalls],
    max_match_date_year: int = 2024,
    penalty_c: float = 0.2,
    frailty_sd: float = 0.75,
    era: str = "all",
) -> DeclarationHazard:
    """Penalised logistic declaration hazard on the boundary panel.

    ``era`` is a predeclared era scheme (see ``_era_weights``) selected
    on the 2024 inner diagnostics; declaration rates fell sharply in
    2024, so recent-era weighting is a candidate specification.
    """
    features, label, year = _declaration_panel(
        deliveries, time_models=time_models, max_match_date_year=max_match_date_year
    )
    keep, weights = _era_weights(year, era, max_match_date_year)
    features, label, weights = features[keep], label[keep], weights[keep]
    if label.sum() == 0:
        raise ValueError("no declared innings in declaration panel")
    model = _penalised_logistic(penalty_c)
    model.fit(features, label, sample_weight=weights)
    return DeclarationHazard(
        intercept=float(model.intercept_[0]),
        coefficients=tuple(float(v) for v in model.coef_[0]),
        frailty_sd=frailty_sd,
        fit_max_year=max_match_date_year,
        n_boundaries=int(len(label)),
        n_declarations=int(label.sum()),
    )


def declaration_hazard_log_loss(
    hazard: DeclarationHazard,
    deliveries: pl.DataFrame,
    *,
    time_models: dict[int, LatentAvailableBalls],
    year: int,
) -> dict[str, float]:
    """Held-out-year hazard log loss / Brier (selection diagnostic)."""
    features, label, _year = _declaration_panel(
        deliveries,
        time_models=time_models,
        max_match_date_year=year,
        min_match_date_year=year,
    )
    probs = np.clip(hazard.probabilities(features), 1e-9, 1.0 - 1e-9)
    return {
        "log_loss": float(-np.mean(label * np.log(probs) + (1 - label) * np.log(1 - probs))),
        "brier": float(np.mean((probs - label) ** 2)),
        "n_boundaries": int(len(label)),
        "n_declarations": int(label.sum()),
        "mean_prob": float(np.mean(probs)),
        "base_rate": float(np.mean(label)),
    }


def _follow_on_panel(
    deliveries: pl.DataFrame,
    *,
    time_models: dict[int, LatentAvailableBalls],
    max_match_date_year: int,
    min_match_date_year: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    context = _innings_context(
        deliveries,
        max_match_date_year=max_match_date_year,
        min_match_date_year=min_match_date_year,
    )
    by_match: dict[str, list[dict[str, Any]]] = {}
    for row in context.iter_rows(named=True):
        by_match.setdefault(row["match_id"], []).append(row)
    feature_rows: list[dict[str, float]] = []
    labels: list[float] = []
    for rows in by_match.values():
        rows.sort(key=lambda r: r["innings_index"])
        if len(rows) < 3:
            continue
        days = scheduled_days_of(rows[0]["competition_id"]) or 5
        deficit = rows[0]["innings_runs"] - rows[1]["innings_runs"]
        if deficit < follow_on_threshold(days):
            continue
        bowled = rows[0]["innings_legal"] + rows[1]["innings_legal"]
        forecast_rem = (
            float(time_models[days].expected_remaining(float(bowled))) / 6.0
            if days in time_models
            else max(days * LEGAL_BALLS_PER_DAY - bowled, 0) / 6.0
        )
        feature_rows.append(
            {
                "deficit": float(deficit),
                "forecast_rem_overs": forecast_rem,
                "scheduled_rem_overs": max(days * LEGAL_BALLS_PER_DAY - bowled, 0) / 6.0,
                "innings2_legal": float(rows[1]["innings_legal"]),
                "is_fc": float(rows[0]["competition_id"] == "fc"),
                "year": float(rows[0]["match_date"].year),
            }
        )
        labels.append(float(rows[2]["innings_team"] == rows[1]["innings_team"]))
    if not feature_rows:
        return np.zeros((0, len(FOLLOW_ON_FEATURES))), np.zeros(0)
    features = _follow_on_feature_matrix(
        deficit=np.array([r["deficit"] for r in feature_rows]),
        forecast_rem_overs=np.array([r["forecast_rem_overs"] for r in feature_rows]),
        scheduled_rem_overs=np.array([r["scheduled_rem_overs"] for r in feature_rows]),
        innings2_legal=np.array([r["innings2_legal"] for r in feature_rows]),
        is_fc=np.array([r["is_fc"] for r in feature_rows]),
        year=np.array([r["year"] for r in feature_rows]),
    )
    return features, np.asarray(labels)


def fit_follow_on_model(
    deliveries: pl.DataFrame,
    *,
    time_models: dict[int, LatentAvailableBalls],
    max_match_date_year: int = 2024,
    penalty_c: float = 0.5,
) -> FollowOnModel:
    """Shrunk logistic follow-on model on eligible decisions."""
    features, label = _follow_on_panel(
        deliveries, time_models=time_models, max_match_date_year=max_match_date_year
    )
    if len(label) == 0 or label.sum() in (0, len(label)):
        raise ValueError("follow-on panel has no variation")
    model = _penalised_logistic(penalty_c)
    model.fit(features, label)
    return FollowOnModel(
        intercept=float(model.intercept_[0]),
        coefficients=tuple(float(v) for v in model.coef_[0]),
        fit_max_year=max_match_date_year,
        n_eligible=int(len(label)),
        n_enforced=int(label.sum()),
    )


def follow_on_log_loss(
    model: FollowOnModel,
    deliveries: pl.DataFrame,
    *,
    time_models: dict[int, LatentAvailableBalls],
    year: int,
) -> dict[str, float]:
    features, label = _follow_on_panel(
        deliveries,
        time_models=time_models,
        max_match_date_year=year,
        min_match_date_year=year,
    )
    if len(label) == 0:
        return {"log_loss": float("nan"), "n": 0}
    probs = np.clip(model.probability(features), 1e-9, 1.0 - 1e-9)
    return {
        "log_loss": float(-np.mean(label * np.log(probs) + (1 - label) * np.log(1 - probs))),
        "brier": float(np.mean((probs - label) ** 2)),
        "n": int(len(label)),
        "enforced_rate": float(np.mean(label)),
        "mean_prob": float(np.mean(probs)),
    }


def fit_draw_policy(
    matches: pl.DataFrame,
    deliveries: pl.DataFrame,
    *,
    max_match_date_year: int = 2024,
    dispersion_multiplier: float = 2.0,
    frailty_sd: float = 0.75,
    declaration_penalty_c: float = 0.2,
    declaration_era: str = "all",
    follow_on_penalty_c: float = 0.5,
) -> DrawPolicy:
    """Fit the full M14 draw policy on pre-2025 data only.

    ``dispersion_multiplier`` and ``frailty_sd`` are simulator-scale
    parameters selected on the 2024 inner replay (fits <=2023); the
    defaults encode that selection and the shipped policy refits all
    tabular components on <=2024. See artifacts/milestone-14/draw/.
    """
    _assert_fit_year(max_match_date_year)
    time_models = fit_latent_available_balls(
        matches, deliveries, max_match_date_year=max_match_date_year
    )
    declaration = fit_declaration_hazard(
        deliveries,
        time_models=time_models,
        max_match_date_year=max_match_date_year,
        penalty_c=declaration_penalty_c,
        frailty_sd=frailty_sd,
        era=declaration_era,
    )
    follow_on_model = fit_follow_on_model(
        deliveries,
        time_models=time_models,
        max_match_date_year=max_match_date_year,
        penalty_c=follow_on_penalty_c,
    )
    return DrawPolicy(
        time_models=time_models,
        declaration=declaration,
        follow_on_model=follow_on_model,
        dispersion=LatentDispersion.from_multiplier(dispersion_multiplier),
        fit_info={
            "fit_max_year": max_match_date_year,
            "dispersion_multiplier": dispersion_multiplier,
            "frailty_sd": frailty_sd,
            "declaration_penalty_c": declaration_penalty_c,
            "declaration_era": declaration_era,
            "follow_on_penalty_c": follow_on_penalty_c,
            "source": "Milestone 14 draw recalibration, pre-2025 fit",
        },
    )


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
                        batting_xi=setup.batting_xis[team][:11],
                        bowling_xi=setup.bowling_xis[1 - team][:11],
                        batting_xi_known=setup.xi_known[team],
                        bowling_xi_known=setup.xi_known[1 - team],
                        match_date=setup.match_date,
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

    def counts(self) -> dict[str, int]:
        """Raw outcome counts (tie separate; fold into draw to score)."""
        return {
            "team_0_win": int(np.sum(self.outcome == TEAM0_WIN)),
            "draw": int(np.sum(self.outcome == DRAW)),
            "team_1_win": int(np.sum(self.outcome == TEAM1_WIN)),
            "tie": int(np.sum(self.outcome == TIE)),
            "n_sims": int(len(self.outcome)),
        }

    def probabilities(self, *, smoothed: bool = False) -> dict[str, float]:
        """Outcome probabilities; ``smoothed`` applies Jeffreys alpha=0.5.

        Smoothing is over the three scored classes (team_0 / draw+tie /
        team_1): (k + 0.5) / (n + 1.5), the predeclared M14 scoring
        rule. The tie probability is reported unsmoothed within the
        draw mass split by raw counts.
        """
        n = len(self.outcome)
        counts = self.counts()
        if not smoothed:
            return {
                "team_0_win": counts["team_0_win"] / n,
                "draw": counts["draw"] / n,
                "team_1_win": counts["team_1_win"] / n,
                "tie": counts["tie"] / n,
                "n_sims": n,
            }
        draw_mass = (counts["draw"] + counts["tie"] + 0.5) / (n + 1.5)
        tie_share = counts["tie"] / max(counts["draw"] + counts["tie"], 1)
        return {
            "team_0_win": (counts["team_0_win"] + 0.5) / (n + 1.5),
            "draw": draw_mass * (1.0 - tie_share),
            "team_1_win": (counts["team_1_win"] + 0.5) / (n + 1.5),
            "tie": draw_mass * tie_share,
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


def _declaration_hazard_rows(
    state: TestSimulationState,
    rows: np.ndarray,
    *,
    policy: DrawPolicy,
    frailty: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Rows declaring at this over boundary under the stochastic hazard.

    The captain sees scheduled time remaining and the forecast
    distribution of remaining available time conditional on balls
    bowled -- never the realised sampled expiry (the M13 rule's
    perfect foresight). Support guardrails keep the fitted logit from
    extrapolating to states with no declared innings in the fit panel
    (e.g. declaring a first innings under 180).
    """
    hazard = policy.declaration
    if hazard is None or len(rows) == 0:
        return rows[:0]
    innings = state.innings_number[rows].astype(np.float64)
    score = state.score[rows].astype(np.float64)
    wickets = state.wickets[rows].astype(np.float64)
    batting_prev, other_total = state._team_totals(rows)  # noqa: SLF001
    lead = batting_prev + score - other_total
    bowled = state.match_legal_balls[rows].astype(np.float64)
    days = int(state.setup.scheduled_days or 5)
    model = policy.time_model(days)
    if model is not None:
        forecast_rem = model.expected_remaining(bowled) / 6.0
    else:
        forecast_rem = np.maximum(state.setup.budget_balls - bowled, 0) / 6.0
    is_fc = float(state.setup.competition == "fc")
    features = _declaration_feature_matrix(
        innings=innings,
        lead=lead,
        score=score,
        wickets=wickets,
        forecast_rem_overs=forecast_rem,
        scheduled_rem_overs=np.maximum(state.setup.budget_balls - bowled, 0) / 6.0,
        is_fc=np.full(len(rows), is_fc),
        follow_on=state.follow_on_enforced[rows].astype(np.float64),
        year=np.full(len(rows), float(state.setup.season_start_year)),
        innings_legal=state.legal_balls[rows].astype(np.float64),
    )
    captain_frailty = frailty[rows, state.batting_team[rows]]
    probs = np.clip(hazard.probabilities(features, captain_frailty), 0.0, 0.95)
    eligible = (
        (innings <= 3)
        & (state.legal_balls[rows] > 0)
        & (wickets < 10)
        & ((wickets >= 2) | (lead >= 400))
        & ~((innings == 1) & (score < 180))
        & ~((innings == 2) & (score < 50))
        & ~((innings == 3) & (lead < -100))
    )
    declare = eligible & (rng.random(len(rows)) < probs)
    return rows[declare]


def _finish_innings(
    state: TestSimulationState,
    rows: np.ndarray,
    rng: np.random.Generator,
    follow_on_rates: dict[str, float],
    policy: DrawPolicy | None = None,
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
            days = int(state.setup.scheduled_days or 5)
            threshold = follow_on_threshold(days)
            enforce_prob = _follow_on_probability(deficit, follow_on_rates)
            if policy is not None and policy.follow_on_model is not None and deficit >= threshold:
                bowled = float(state.match_legal_balls[row])
                model = policy.time_model(days)
                forecast_rem = (
                    float(model.expected_remaining(bowled)) / 6.0
                    if model is not None
                    else max(state.setup.budget_balls - bowled, 0) / 6.0
                )
                features = _follow_on_feature_matrix(
                    deficit=np.array([float(deficit)]),
                    forecast_rem_overs=np.array([forecast_rem]),
                    scheduled_rem_overs=np.array([max(state.setup.budget_balls - bowled, 0) / 6.0]),
                    innings2_legal=np.array([float(state.totals_legal[row, 1])]),
                    is_fc=np.array([float(state.setup.competition == "fc")]),
                    year=np.array([float(state.setup.season_start_year)]),
                )
                enforce_prob = float(policy.follow_on_model.probability(features)[0])
            if deficit >= threshold and rng.random() < enforce_prob:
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
    policy: DrawPolicy | None = None,
    max_attempts: int = 20000,
) -> TestMatchResult:
    """Simulate a multi-day match from ``entry`` (default: match start).

    ``predictor`` follows the simulator protocol (prepare(contexts) +
    predict(state, active_idx)); wrap with FactorPredictor for
    particle-filter conditions (one factor pair per simulation).

    ``policy`` is the Milestone 14 draw-recalibration bundle; components
    present in it replace the corresponding M13 mechanism (latent
    available-balls model over ``time_budget`` samples, stochastic
    declaration hazard over the deterministic rule, logistic follow-on
    over bucket rates, plus latent dispersion). ``policy=None``
    reproduces M13 behaviour exactly.
    """
    entry = entry or TestEntryState()
    rng = np.random.default_rng(seed)
    budget = setup.budget_balls
    days = int(setup.scheduled_days or 5)
    bowled_before = (
        int(
            sum(t["legal_balls"] for t in entry.innings_totals)
            if entry.match_legal_balls_before_innings is None
            else entry.match_legal_balls_before_innings
        )
        + entry.legal_balls
    )
    time_model = policy.time_model(days) if policy is not None else None
    if time_model is not None:
        # Censoring-aware latent available balls, conditioned on play
        # already possible through the truncated posterior.
        available = time_model.sample_available(rng, n_sims, condition_on=bowled_before)
    else:
        if time_budget is None:
            time_budget = TimeBudget(
                lost_balls_samples={days: np.zeros(1, dtype=np.int64)},
                scheduled_days=days,
            )
        available = time_budget.sample_available(rng, n_sims, budget)
        # Condition on play already possible: available time must cover
        # balls already bowled (resample lost balls until it does, bounded).
        for _ in range(50):
            short = available < bowled_before
            if not short.any():
                break
            available[short] = time_budget.sample_available(rng, int(short.sum()), budget)
        available = np.maximum(available, bowled_before)
    # Captain frailty (per team) and latent environment factors, both
    # antithetic for variance reduction in paired comparisons.
    frailty = np.zeros((n_sims, 2))
    if policy is not None and policy.declaration is not None and policy.declaration.frailty_sd > 0:
        half = (n_sims + 1) // 2
        drawn = rng.normal(0.0, policy.declaration.frailty_sd, size=(half, 2))
        frailty = np.vstack([drawn, -drawn])[:n_sims]
    dispersion_factors = None
    if policy is not None and policy.dispersion is not None:
        dispersion_factors = policy.dispersion.sample(rng, n_sims)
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
            if policy is not None and policy.declaration is not None:
                declaring = _declaration_hazard_rows(
                    state, at_over_start, policy=policy, frailty=frailty, rng=rng
                )
            else:
                declaring = _declaration_rows(
                    state, at_over_start, aggression=declaration_aggression
                )
                # Do not declare before any ball of the innings / at entry
                # state with no balls bowled in this innings.
                declaring = declaring[state.legal_balls[declaring] > 0]
            if len(declaring):
                innings_idx = (state.innings_number[declaring] - 1).astype(int)
                state.declared[declaring, innings_idx] = True
                _finish_innings(state, declaring, rng, rates, policy=policy)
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
        if dispersion_factors is not None and policy is not None and policy.dispersion is not None:
            factors = dispersion_factors[active_idx].copy()
            innings_offset = (state.innings_number[active_idx] - 1).astype(np.float64)
            factors[:, 0] += policy.dispersion.scoring_drift_per_innings * innings_offset
            factors[:, 1] += policy.dispersion.wicket_drift_per_innings * innings_offset
            probabilities = adjust_probabilities(probabilities, factors, "TEST")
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
            _finish_innings(state, active_idx[innings_end], rng, rates, policy=policy)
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
