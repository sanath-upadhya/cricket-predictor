"""Milestone 10 particle-filter tests (synthetic, no live data)."""

from __future__ import annotations

import numpy as np
import pytest

from cricket_predictor.evaluation.metrics import OUTCOME_CLASSES
from cricket_predictor.live import _infer_transition
from cricket_predictor.simulator.particle_filter import (
    FactorPredictor,
    ParticleFilter,
    adjust_probabilities,
    particle_filter_enabled,
)

BASE = np.array([0.35, 0.35, 0.08, 0.01, 0.11, 0.002, 0.05, 0.035, 0.008, 0.005])
BASE = BASE / BASE.sum()


def test_zero_factor_returns_base() -> None:
    adjusted = adjust_probabilities(BASE, np.zeros(2))
    assert np.allclose(adjusted, BASE, atol=1e-12)


def test_posterior_predictive_sums_to_one() -> None:
    pf = ParticleFilter(n_particles=256, seed=1)
    predictive = pf.predict(BASE)
    assert predictive.shape == (10,)
    assert predictive.sum() == pytest.approx(1.0)
    assert (predictive > 0).all()


def test_filter_recovers_known_scoring_factor() -> None:
    rng = np.random.default_rng(7)
    true_factor = np.array([0.10, 0.0])  # strongly batting-friendly
    true_probs = adjust_probabilities(BASE, true_factor)
    pf = ParticleFilter(n_particles=1024, seed=3)
    for _ in range(480):
        outcome = int(rng.choice(10, p=true_probs))
        pf.update(BASE, outcome)
    mean = pf.posterior_mean()
    assert mean[0] > 0.03  # moved toward the truth from prior mean 0
    assert abs(mean[0] - true_factor[0]) < 0.08
    assert pf.balls_observed == 480


def test_ess_and_resampling() -> None:
    pf = ParticleFilter(n_particles=512, seed=5)
    assert pf.ess == pytest.approx(512, rel=0.01)
    # Repeated wickets are unlikely under the base distribution and
    # concentrate weight on wicket-prone particles.
    for _ in range(60):
        pf.update(BASE, OUTCOME_CLASSES.index("wicket"))
    assert pf.resamples > 0
    assert pf.ess > 0.25 * pf.n_particles  # resampling restores ESS
    assert pf.posterior_mean()[1] > 0.05  # wicket factor learned


def test_group_outcome_update() -> None:
    pf = ParticleFilter(n_particles=256, seed=2)
    pf.update(BASE, (OUTCOME_CLASSES.index("wide"), OUTCOME_CLASSES.index("no_ball")))
    assert pf.balls_observed == 1
    assert pf.predict(BASE).sum() == pytest.approx(1.0)


def test_innings_transition_resets_wicket_carries_scoring() -> None:
    pf = ParticleFilter(n_particles=1024, seed=11)
    for _ in range(80):
        pf.update(BASE, OUTCOME_CLASSES.index("6"))
    before = pf.posterior_mean().copy()
    pf.transition_innings()
    after = pf.posterior_mean()
    assert pf.innings_number == 2
    # Scoring factor carries (small drift only); wicket factor resets
    # toward the prior mean of zero.
    assert abs(after[0] - before[0]) < 0.02
    assert abs(after[1]) < abs(before[1])


def test_no_history_fallback_is_prior() -> None:
    pf = ParticleFilter(n_particles=2048, seed=13)
    summary = pf.summary()
    assert summary.balls_observed == 0
    assert abs(summary.scoring_mean) < 0.01
    assert "still learning" in summary.label
    # Prior predictive is close to the static distribution.
    assert np.abs(pf.predict(BASE) - BASE).max() < 0.01


def test_sample_factors_shape_and_determinism() -> None:
    pf = ParticleFilter(n_particles=256, seed=17)
    first = pf.sample_factors(100, seed=42)
    second = pf.sample_factors(100, seed=42)
    assert first.shape == (100, 2)
    assert np.array_equal(first, second)


def test_factor_predictor_constant_and_per_row() -> None:
    class Stub:
        def predict(self, state, active_idx):  # noqa: ANN001, ANN202
            return np.tile(BASE, (len(active_idx), 1))

    constant = FactorPredictor(Stub(), np.array([0.05, 0.0]))
    out = constant.predict(None, np.array([0, 1, 2]))
    assert out.shape == (3, 10)
    assert np.allclose(out.sum(axis=1), 1.0)
    assert out[0, OUTCOME_CLASSES.index("6")] > BASE[OUTCOME_CLASSES.index("6")]

    per_row = FactorPredictor(Stub(), np.array([[0.05, 0.0], [-0.05, 0.0]]))
    out = per_row.predict(None, np.array([1, 0]))
    assert out[0, OUTCOME_CLASSES.index("6")] < out[1, OUTCOME_CLASSES.index("6")]


def test_state_diff_inference() -> None:
    prev = {"innings_number": 1, "score": 100, "wickets": 2, "legal_balls": 60}
    four = {"innings_number": 1, "score": 104, "wickets": 2, "legal_balls": 61}
    assert _infer_transition(prev, four) == OUTCOME_CLASSES.index("4")
    wicket = {"innings_number": 1, "score": 100, "wickets": 3, "legal_balls": 61}
    assert _infer_transition(prev, wicket) == OUTCOME_CLASSES.index("wicket")
    wide = {"innings_number": 1, "score": 101, "wickets": 2, "legal_balls": 60}
    assert _infer_transition(prev, wide) == (
        OUTCOME_CLASSES.index("wide"),
        OUTCOME_CLASSES.index("no_ball"),
    )
    # Multi-ball gap: ambiguous, never fabricated.
    gap = {"innings_number": 1, "score": 112, "wickets": 2, "legal_balls": 66}
    assert _infer_transition(prev, gap) is None
    # Run-out with runs completed: ambiguous.
    run_out = {"innings_number": 1, "score": 102, "wickets": 3, "legal_balls": 61}
    assert _infer_transition(prev, run_out) is None
    # Regression: no update.
    regressed = {"innings_number": 1, "score": 99, "wickets": 2, "legal_balls": 61}
    assert _infer_transition(prev, regressed) is None


def test_summary_labelling() -> None:
    pf = ParticleFilter(n_particles=512, seed=19)
    for _ in range(60):
        pf.update(BASE, OUTCOME_CLASSES.index("4"))
    summary = pf.summary().to_dict()
    assert summary["enabled"] is True
    assert summary["method"] == "particle-filter"
    assert summary["balls_observed"] == 60
    assert (
        summary["scoring_interval"][0] <= summary["scoring_mean"] <= summary["scoring_interval"][1]
    )
    assert "conditions adjustment" in summary["label"]


def test_env_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CRICKET_PARTICLE_FILTER", raising=False)
    assert particle_filter_enabled() is True  # gate passed, default on
    monkeypatch.setenv("CRICKET_PARTICLE_FILTER", "0")
    assert particle_filter_enabled() is False
