"""Milestone 14: Test draw recalibration (censored time, hazard, dispersion)."""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import polars as pl
import pytest

from cricket_predictor.simulator.engine import EventTable
from cricket_predictor.simulator.test_match import (
    DeclarationHazard,
    DrawPolicy,
    FollowOnModel,
    LatentAvailableBalls,
    LatentDispersion,
    TimeBudget,
    fit_declaration_hazard,
    fit_follow_on_model,
    fit_latent_available_balls,
    load_draw_policy,
    simulate_test_match,
)
from cricket_predictor.simulator.test_match import TestEntryState as EntryState
from cricket_predictor.simulator.test_match import TestMatchSetup as MatchSetup


class _ConstantPredictor:
    def prepare(self, contexts) -> None:
        pass

    def predict(self, state, active_idx) -> np.ndarray:
        # 0,1,2,3,4,5,6,wicket,wide,no_ball
        probs = np.array([0.62, 0.24, 0.03, 0.005, 0.045, 0.001, 0.01, 0.02, 0.012, 0.017])
        return np.tile(probs / probs.sum(), (len(active_idx), 1))


def _setup() -> MatchSetup:
    order_a = [f"a{i}" for i in range(11)]
    order_b = [f"b{i}" for i in range(11)]
    return MatchSetup(
        competition="test",
        team_names=("Alpha", "Beta"),
        batting_orders=(tuple(order_a), tuple(order_b)),
        bowling_pools=(tuple(order_a[6:]), tuple(order_b[6:])),
        venue_id="venue:ground",
        season_start_year=2024,
        rules_version="test-drs-modern",
        toss_winner_team=0,
        toss_decision="bat",
    )


def _time_model() -> LatentAvailableBalls:
    return LatentAvailableBalls(
        scheduled_days=5,
        weights=(0.72, 0.28),
        lost_means=(107.0, 387.0),
        lost_sds=(66.0, 666.0),
    )


def test_latent_available_balls_tail_and_conditioning() -> None:
    model = _time_model()
    # The M13 truncated sample guaranteed >= 2162 balls; the latent
    # model puts real mass in the washout tail where draws live.
    assert float(model.cdf_available(1800.0)) > 0.04
    assert float(model.cdf_available(2160.0)) > 0.08
    rng = np.random.default_rng(0)
    available = model.sample_available(rng, 4000, stratified=False)
    assert np.quantile(available, 0.1) < 2160
    assert 2400 < np.median(available) < 2700
    # Mid-match entry conditions on balls bowled (truncated posterior).
    conditioned = model.sample_available(rng, 500, condition_on=2000)
    assert conditioned.min() >= 2000
    # Forecast remaining time shrinks as balls are bowled, and exceeds
    # the naive scheduled remainder late (survivor conditioning).
    assert model.expected_remaining(0.0) > model.expected_remaining(1620.0) > 0
    assert 0.0 < model.prob_remaining_below(1620.0, 360.0) < 1.0


def _synthetic_matches_deliveries(n_matches: int = 400, seed: int = 1):
    """Matches generated from a known latent-A mixture + result times."""
    rng = np.random.default_rng(seed)
    true_model = _time_model()
    available = true_model.sample_available(rng, n_matches, stratified=False)
    # Result time (balls to a result) independent of A: competing risk.
    result_time = rng.normal(1950, 420, size=n_matches).clip(600, 2900)
    balls = np.minimum(available, result_time).astype(int)
    is_draw = available <= result_time
    match_rows = []
    delivery_rows = []
    for i in range(n_matches):
        match_id = f"m{i}"
        year = 2018 + (i % 6)
        match_rows.append(
            {
                "match_id": match_id,
                "competition_id": "test",
                "match_date": date(year, 6, 1),
                "outcome_result": "draw" if is_draw[i] else None,
                "dates": [date(year, 6, 1 + d) for d in range(5)],
            }
        )
        # One delivery row per innings carrying the legal-ball total is
        # enough for the time fit (it aggregates legal balls/wickets).
        delivery_rows.append(
            {
                "match_id": match_id,
                "competition_id": "test",
                "match_date": date(year, 6, 1),
                "innings_index": 4,
                "innings_team": "Alpha",
                "is_legal_delivery": int(balls[i]),
                "wicket_count": 3 if is_draw[i] else 10,
                "runs_total": 300,
                "score_before": 0,
                "wickets_before": 0,
                "legal_balls_before_in_innings": 0,
            }
        )
    matches = pl.DataFrame(match_rows)
    deliveries = pl.DataFrame(delivery_rows)
    return matches, deliveries, true_model


def test_censored_fit_recovers_latent_available_distribution() -> None:
    matches, deliveries, true_model = _synthetic_matches_deliveries()
    fitted = fit_latent_available_balls(
        matches, deliveries, max_match_date_year=2023, era_by_days={5: "all"}
    )[5]
    assert fitted.n_matches == 400
    assert fitted.n_exact > 40
    # Recovered CDF close to truth at draw-relevant points, despite
    # most matches being right-censored by results.
    for point in (1800.0, 2160.0, 2500.0):
        assert (
            abs(float(fitted.cdf_available(point)) - float(true_model.cdf_available(point))) < 0.09
        )


def test_fit_cutoff_rejects_sealed_years() -> None:
    matches, deliveries, _ = _synthetic_matches_deliveries(n_matches=20)
    with pytest.raises(ValueError, match="sealed|pre-2025"):
        fit_latent_available_balls(matches, deliveries, max_match_date_year=2026)
    with pytest.raises(ValueError, match="pre-2025"):
        fit_latent_available_balls(matches, deliveries, max_match_date_year=2025)


def _policy() -> DrawPolicy:
    hazard = DeclarationHazard(
        intercept=-6.0,
        coefficients=tuple([0.0] * 4 + [0.8, 0.3, 0.5, 0.0, 0.2, 0.6] + [0.0] * 9),
        frailty_sd=0.75,
    )
    follow_on = FollowOnModel(intercept=-1.0, coefficients=(0.5, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0))
    return DrawPolicy(
        time_models={5: _time_model()},
        declaration=hazard,
        follow_on_model=follow_on,
        dispersion=LatentDispersion.from_multiplier(2.0),
    )


def test_simulate_with_policy_counts_and_smoothing() -> None:
    result = simulate_test_match(
        _setup(),
        _ConstantPredictor(),
        EventTable.canonical(),
        entry=EntryState(),
        n_sims=60,
        seed=7,
        policy=_policy(),
    )
    counts = result.counts()
    assert counts["n_sims"] == 60
    assert counts["team_0_win"] + counts["draw"] + counts["team_1_win"] + counts["tie"] == 60
    raw = result.probabilities()
    smoothed = result.probabilities(smoothed=True)
    for probs in (raw, smoothed):
        total = probs["team_0_win"] + probs["draw"] + probs["team_1_win"] + probs["tie"]
        assert abs(total - 1.0) < 1e-9
    # Jeffreys smoothing never returns an exact zero for a scored class.
    assert smoothed["draw"] + smoothed["tie"] > 0
    assert smoothed["team_0_win"] > 0 and smoothed["team_1_win"] > 0
    # Latent time model: some simulations get far less than the M13
    # guaranteed 2162 balls (washout tail), most get near-full time.
    assert result.available_balls.min() < 2162
    assert np.median(result.available_balls) > 2200


def test_policy_none_reproduces_legacy_time_budget() -> None:
    budget = TimeBudget({5: np.array([288]), 4: np.array([172])})
    result = simulate_test_match(
        _setup(),
        _ConstantPredictor(),
        EventTable.canonical(),
        n_sims=20,
        seed=3,
        time_budget=budget,
    )
    assert set(result.available_balls.tolist()) == {2700 - 288}


def test_draw_policy_round_trip_and_bundle_loading(tmp_path) -> None:
    policy = _policy()
    restored = DrawPolicy.from_dict(json.loads(json.dumps(policy.to_dict())))
    assert restored.time_models[5].lost_means == policy.time_models[5].lost_means
    assert restored.declaration is not None and restored.declaration.frailty_sd == 0.75
    assert restored.dispersion is not None and restored.dispersion.multiplier == 2.0
    # Old bundle (no policy file) loads as None -> M13 behaviour.
    assert load_draw_policy(tmp_path) is None
    state = tmp_path / "state"
    state.mkdir()
    (state / "test_draw_policy.json").write_text(json.dumps(policy.to_dict()))
    loaded = load_draw_policy(tmp_path)
    assert loaded is not None and loaded.follow_on_model is not None


def test_declaration_and_follow_on_fits_on_synthetic_panel() -> None:
    """Hazard/follow-on fits run end-to-end on a small synthetic panel."""
    rng = np.random.default_rng(2)
    rows = []
    for match in range(120):
        year = 2020 + match % 4
        # Innings totals: team A big, B small (follow-on eligible often).
        innings = [
            ("Alpha", int(rng.normal(450, 60)), 10, 720),
            ("Beta", int(rng.normal(200, 50)), 10, 420),
            # Alternate follow-on enforcement so the label varies.
            ("Beta" if match % 2 == 0 else "Alpha", int(rng.normal(280, 60)), 6, 480),
            ("Alpha" if match % 2 == 0 else "Beta", 120, 4, 240),
        ]
        for index, (team, runs, wickets, legal) in enumerate(innings, start=1):
            # Emit over-boundary deliveries only (legal multiples of 6
            # are what the panel reads; score/wickets interpolate).
            for ball in range(6, legal + 1, 6):
                frac = ball / legal
                rows.append(
                    {
                        "match_id": f"s{match}",
                        "competition_id": "test",
                        "match_date": date(year, 6, 1),
                        "innings_index": index,
                        "innings_team": team,
                        "legal_balls_before_in_innings": ball - 1,
                        "score_before": int(runs * frac) - 1,
                        "wickets_before": min(int(wickets * frac), 9),
                        "runs_total": max(int(round(runs * 6 / legal)), 1),
                        "wicket_count": 0,
                        "is_legal_delivery": True,
                    }
                )
            # Final delivery carries the innings wicket total.
            rows.append(
                {
                    "match_id": f"s{match}",
                    "competition_id": "test",
                    "match_date": date(year, 6, 1),
                    "innings_index": index,
                    "innings_team": team,
                    "legal_balls_before_in_innings": legal,
                    "score_before": runs,
                    "wickets_before": 0,
                    "runs_total": 0,
                    "wicket_count": wickets,
                    "is_legal_delivery": False,
                }
            )
    # Categorical IDs, as in bundle tables (regression: v7 build).
    deliveries = pl.DataFrame(rows).with_columns(
        pl.col("match_id").cast(pl.Categorical),
        pl.col("competition_id").cast(pl.Categorical),
        pl.col("innings_team").cast(pl.Categorical),
    )
    time_models = {5: _time_model()}
    hazard = fit_declaration_hazard(deliveries, time_models=time_models, max_match_date_year=2023)
    assert hazard.n_declarations > 50
    assert len(hazard.coefficients) == 19
    follow_on = fit_follow_on_model(deliveries, time_models=time_models, max_match_date_year=2023)
    assert follow_on.n_eligible > 50
    assert 0 < follow_on.n_enforced < follow_on.n_eligible


def test_censored_fit_accepts_categorical_delivery_keys() -> None:
    # Bundle tables carry categorical match_id/competition_id in
    # deliveries vs string in matches; the fit must normalise join keys
    # (regression: bundle v7 build SchemaError).
    matches, deliveries, _ = _synthetic_matches_deliveries(n_matches=60)
    deliveries = deliveries.with_columns(
        pl.col("match_id").cast(pl.Categorical),
        pl.col("competition_id").cast(pl.Categorical),
    )
    fitted = fit_latent_available_balls(
        matches, deliveries, max_match_date_year=2023, era_by_days={5: "all"}
    )[5]
    assert fitted.n_matches == 60
