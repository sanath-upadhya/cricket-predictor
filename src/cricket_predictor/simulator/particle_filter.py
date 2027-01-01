"""Sequential Monte Carlo over latent match conditions (Milestone 10).

Two latent factors shift the static model's outcome log-probabilities:

- ``scoring``: match-level scoring environment (pitch pace, outfield,
  dew). Positive values move mass from dots/wickets toward singles and
  boundaries. It carries across the innings break with a small drift.
- ``wicket``: innings-level wicket propensity. Positive values move
  mass toward wickets/dots and away from boundaries. It resets at the
  innings break; 2024 empirical-Bayes analysis preferred independent
  innings factors for this direction.

Loadings were estimated on 2024 only (ridge-regularised empirical-Bayes
marginal likelihood around hand-set cricket loadings); prior scales
were selected by 2024 sequential replay. No 2025 data informed any
constant in this module, and 2026 remains sealed. See
``reports/milestone-10-particle-filtering.md``. Milestone 12 refits the
same procedure for men's ODI/List A (``ODI_*`` constants below, fitted
on 2024 ODI/List A only) and re-gates on 2025; the ODI filter is
enabled by default only if that gate passes.

The filter is deliberately small: two dimensions, a few hundred to a
thousand particles, systematic resampling when the effective sample
size falls below half the particle count, and Liu-West roughening
(shrinkage ``a=0.98`` toward the posterior mean plus jitter) so the
particle cloud cannot collapse to a single point.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

import numpy as np

from cricket_predictor.evaluation.metrics import OUTCOME_CLASSES
from cricket_predictor.logs import log_event

logger = logging.getLogger("cricket_predictor.simulator")

# Outcome order: 0, 1, 2, 3, 4, 5, 6, wicket, wide, no_ball.
FACTOR_NAMES = ("scoring", "wicket")
# Milestone 14 refit against the shipped 5-seed T20 ensemble: loadings
# fitted on 2024 only, scales 0.04/0.12/0.01 selected by 2024 replay.
# 2025 gate passed: log loss 1.565368 -> 1.565219 (diff -0.000149,
# match-bootstrap 95% CI [-0.000205, -0.000096]), ECE 0.001252 ->
# 0.001175; enabled by default. See
# reports/milestone-14-model-improvements.md.
LOADINGS = np.array(
    [
        [-1.0105, 0.4740, 0.3912, 0.6016, 1.0326, 1.0468, 0.9596, -0.9218, 0.1444, 0.1822],
        [0.1266, 0.0942, 0.5137, -0.2562, -0.3846, -0.3933, -0.6278, 0.5732, -0.0658, -0.0811],
    ],
    dtype=np.float64,
)
PRIOR_SD = np.array([0.04, 0.12], dtype=np.float64)
INNINGS_DRIFT_SD = 0.01  # scoring factor drift across the innings break

# Men's ODI/List A constants (Milestone 12): loadings fitted on 2024
# only (142,046 deliveries, ridge empirical Bayes around the T20
# loadings); prior scales/drift selected by 2024 sequential replay
# (best 0.04/0.12/0.01, as T20). 2025 gate passed: log loss
# 1.302280 -> 1.302013 (diff -0.000267, match-bootstrap 95% CI
# [-0.000393, -0.000139]), ECE 0.00253 -> 0.00199; enabled by default.
# See reports/milestone-12-mens-odi.md.
# Milestone 14 refit against the shipped ODI model (remaining-resource
# + weather, 5 seeds): loadings fitted on 2024 only, scales
# 0.03/0.12/0.005 selected by 2024 replay. 2025 gate passed: log loss
# 1.300991 -> 1.300872 (diff -0.000119, CI [-0.000180, -0.000065]),
# ECE 0.001896 -> 0.001800; enabled by default.
ODI_LOADINGS = np.array(
    [
        [-0.5746, 0.4575, 0.2366, 0.6208, 0.7262, 1.0540, 1.0572, -0.8389, 0.0407, 0.1205],
        [-0.1331, -0.1892, 0.1616, -0.2875, -0.4658, -0.4140, -0.2906, 0.9453, 0.0716, 0.1007],
    ],
    dtype=np.float64,
)
ODI_PRIOR_SD = np.array([0.03, 0.12], dtype=np.float64)
ODI_INNINGS_DRIFT_SD = 0.005
ODI_GATE_PASSED = True

# Men's Test/first-class constants (Milestone 13): loadings fitted on
# 2024 only (398,373 deliveries, ridge empirical Bayes around the T20
# loadings); prior scales/drift selected by 2024 sequential replay
# (best 0.03/0.12/0.005). 2025 gate passed: log loss 1.005758 ->
# 1.005528 overall (diff -0.000231, match-bootstrap 95% CI
# [-0.000282, -0.000184]), Test internationals 1.034626 -> 1.034492
# (diff -0.000134, CI [-0.000223, -0.000049]), ECE intact; enabled by
# default. See reports/milestone-13-mens-test.md.
TEST_LOADINGS = np.array(
    [
        [-0.3336, 0.9981, -0.0570, 0.3855, 0.1964, 1.0536, 1.0232, -0.7930, 0.1549, 0.2719],
        [-0.2116, -0.1060, 0.5709, 0.5412, -0.7013, -0.3777, -0.3698, 0.2137, -0.1767, 0.1163],
    ],
    dtype=np.float64,
)
TEST_PRIOR_SD = np.array([0.03, 0.12], dtype=np.float64)
TEST_INNINGS_DRIFT_SD = 0.005
TEST_GATE_PASSED = True

_FORMAT_CONSTANTS = {
    "T20": (LOADINGS, PRIOR_SD, INNINGS_DRIFT_SD, True),
    "ODI": (ODI_LOADINGS, ODI_PRIOR_SD, ODI_INNINGS_DRIFT_SD, ODI_GATE_PASSED),
    "TEST": (TEST_LOADINGS, TEST_PRIOR_SD, TEST_INNINGS_DRIFT_SD, TEST_GATE_PASSED),
}


def format_constants(match_format: str = "T20"):
    """(loadings, prior_sd, innings_drift_sd, enabled_by_default)."""
    return _FORMAT_CONSTANTS.get(match_format, _FORMAT_CONSTANTS["T20"])


LIU_WEST_A = 0.98
DEFAULT_PARTICLES = 1024
DEFAULT_SEED = 20261228


def particle_filter_enabled(match_format: str = "T20") -> bool:
    """Whether predictions use the filter for a format (gate-set default).

    ``CRICKET_PARTICLE_FILTER`` overrides both formats when set.
    """
    override = os.environ.get("CRICKET_PARTICLE_FILTER")
    if override is not None:
        return override not in ("0", "false", "False", "")
    return format_constants(match_format)[3]


def particle_count() -> int:
    """Particle count from the environment, bounded for latency safety."""
    try:
        value = int(os.environ.get("CRICKET_PARTICLE_FILTER_PARTICLES", DEFAULT_PARTICLES))
    except ValueError:
        log_event(
            logger,
            logging.WARNING,
            "config.invalid",
            "CRICKET_PARTICLE_FILTER_PARTICLES is not a number; using the default",
            setting="CRICKET_PARTICLE_FILTER_PARTICLES",
        )
        return DEFAULT_PARTICLES
    return int(min(max(value, 64), 8192))


def adjust_probabilities(
    base: np.ndarray, factors: np.ndarray, match_format: str = "T20"
) -> np.ndarray:
    """Shift outcome probabilities by latent factors and renormalise.

    ``base`` has shape ``(..., 10)``; ``factors`` has shape ``(..., 2)``
    broadcastable against ``base``'s leading dimensions. A zero factor
    returns ``base`` unchanged (up to renormalisation).
    """
    base = np.asarray(base, dtype=np.float64)
    factors = np.asarray(factors, dtype=np.float64)
    if base.shape[-1] != len(OUTCOME_CLASSES):
        raise ValueError("base probabilities must have 10 outcome classes")
    if factors.shape[-1] != 2:
        raise ValueError("factors must have 2 columns (scoring, wicket)")
    logp = np.log(np.clip(base, 1e-300, None)) + factors @ format_constants(match_format)[0]
    logp = logp - logp.max(axis=-1, keepdims=True)
    exp = np.exp(logp)
    return exp / exp.sum(axis=-1, keepdims=True)


@dataclass
class FactorSummary:
    """Posterior summary for the API / frontend caption."""

    enabled: bool
    method: str
    balls_observed: int
    particles: int
    ess: float
    scoring_mean: float
    scoring_interval: tuple[float, float]
    wicket_mean: float
    wicket_interval: tuple[float, float]
    label: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "method": self.method,
            "balls_observed": self.balls_observed,
            "particles": self.particles,
            "ess": round(float(self.ess), 1),
            "scoring_mean": round(float(self.scoring_mean), 4),
            "scoring_interval": [round(float(v), 4) for v in self.scoring_interval],
            "wicket_mean": round(float(self.wicket_mean), 4),
            "wicket_interval": [round(float(v), 4) for v in self.wicket_interval],
            "label": self.label,
        }


def _conditions_label(scoring_mean: float, wicket_mean: float, balls_observed: int) -> str:
    """Plain-English caption; only meaningful once balls have been seen."""
    if balls_observed < 12:
        return "conditions adjustment: still learning from this match"
    parts: list[str] = []
    if scoring_mean >= 0.02:
        parts.append("batting-friendly")
    elif scoring_mean <= -0.02:
        parts.append("bowling-friendly")
    if wicket_mean >= 0.06:
        parts.append("wickets falling more easily than expected")
    elif wicket_mean <= -0.06:
        parts.append("wickets harder to take than expected")
    if not parts:
        return "conditions adjustment: close to pre-match expectations"
    return "conditions adjustment: " + ", ".join(parts)


class ParticleFilter:
    """Bootstrap particle filter over the two latent factors."""

    def __init__(
        self,
        n_particles: int = DEFAULT_PARTICLES,
        seed: int = DEFAULT_SEED,
        prior_sd: np.ndarray | None = None,
        match_format: str = "T20",
    ) -> None:
        if n_particles < 16:
            raise ValueError("n_particles must be at least 16")
        self.n_particles = int(n_particles)
        self.match_format = match_format
        _loadings, default_sd, self.drift_sd, _enabled = format_constants(match_format)
        self.prior_sd = default_sd.copy() if prior_sd is None else np.asarray(prior_sd, float)
        self.rng = np.random.default_rng(seed)
        self.particles = self.rng.normal(0.0, self.prior_sd, size=(self.n_particles, 2))
        self.weights = np.full(self.n_particles, 1.0 / self.n_particles)
        self.balls_observed = 0
        self.innings_number = 1
        self.resamples = 0

    # -- posterior summaries -------------------------------------------------
    @property
    def ess(self) -> float:
        return float(1.0 / np.sum(self.weights**2))

    def posterior_mean(self) -> np.ndarray:
        return self.weights @ self.particles

    def _weighted_quantile(self, values: np.ndarray, q: float) -> float:
        order = np.argsort(values)
        sorted_values = values[order]
        cumulative = np.cumsum(self.weights[order])
        cumulative = cumulative / cumulative[-1]
        return float(np.interp(q, cumulative, sorted_values))

    def summary(self, enabled: bool = True) -> FactorSummary:
        mean = self.posterior_mean()
        intervals = [
            (
                self._weighted_quantile(self.particles[:, j], 0.1),
                self._weighted_quantile(self.particles[:, j], 0.9),
            )
            for j in range(2)
        ]
        return FactorSummary(
            enabled=enabled,
            method="particle-filter",
            balls_observed=self.balls_observed,
            particles=self.n_particles,
            ess=self.ess,
            scoring_mean=float(mean[0]),
            scoring_interval=intervals[0],
            wicket_mean=float(mean[1]),
            wicket_interval=intervals[1],
            label=_conditions_label(float(mean[0]), float(mean[1]), self.balls_observed),
        )

    # -- prediction ----------------------------------------------------------
    def predict(self, base: np.ndarray) -> np.ndarray:
        """Posterior-predictive next-ball distribution for one state."""
        base = np.asarray(base, dtype=np.float64)
        adjusted = adjust_probabilities(
            np.broadcast_to(base, (self.n_particles, len(OUTCOME_CLASSES))),
            self.particles,
            self.match_format,
        )
        predictive = self.weights @ adjusted
        return predictive / predictive.sum()

    def sample_factors(self, n: int, seed: int | None = None) -> np.ndarray:
        """Draw ``n`` factor pairs from the posterior (one per simulation)."""
        rng = np.random.default_rng(DEFAULT_SEED if seed is None else seed)
        indices = rng.choice(self.n_particles, size=n, replace=True, p=self.weights)
        return self.particles[indices].copy()

    # -- updating ------------------------------------------------------------
    def update(self, base: np.ndarray, outcome: int | tuple[int, ...]) -> None:
        """Weight particles by the likelihood of an observed outcome.

        ``outcome`` is an outcome-class index, or a tuple of indices for
        an ambiguous observation (e.g. wide-or-no-ball), in which case
        the likelihood is the summed probability of the group.
        """
        base = np.asarray(base, dtype=np.float64)
        adjusted = adjust_probabilities(
            np.broadcast_to(base, (self.n_particles, len(OUTCOME_CLASSES))),
            self.particles,
            self.match_format,
        )
        if isinstance(outcome, tuple):
            likelihood = adjusted[:, list(outcome)].sum(axis=1)
        else:
            likelihood = adjusted[:, outcome]
        weights = self.weights * np.clip(likelihood, 1e-300, None)
        total = weights.sum()
        if not np.isfinite(total) or total <= 0:
            # Degenerate likelihood (should not happen with clipped
            # probabilities): reset to the prior rather than propagate
            # NaNs into live predictions.
            self._reset_to_prior()
            return
        self.weights = weights / total
        self.balls_observed += 1
        if self.ess < 0.5 * self.n_particles:
            self._resample()

    def _reset_to_prior(self) -> None:
        self.particles = self.rng.normal(0.0, self.prior_sd, size=(self.n_particles, 2))
        self.weights = np.full(self.n_particles, 1.0 / self.n_particles)

    def _resample(self) -> None:
        """Systematic resampling + Liu-West roughening."""
        positions = (self.rng.random() + np.arange(self.n_particles)) / self.n_particles
        cumulative = np.cumsum(self.weights)
        cumulative[-1] = 1.0
        indices = np.searchsorted(cumulative, positions)
        resampled = self.particles[indices]
        mean = self.posterior_mean()
        covariance = np.cov(self.particles.T, aweights=self.weights)
        jitter_covariance = (1.0 - LIU_WEST_A**2) * covariance
        # Guard against a numerically singular jitter covariance.
        jitter_covariance = jitter_covariance + np.eye(2) * 1e-10
        jitter = self.rng.multivariate_normal(np.zeros(2), jitter_covariance, size=self.n_particles)
        self.particles = LIU_WEST_A * resampled + (1.0 - LIU_WEST_A) * mean + jitter
        self.weights = np.full(self.n_particles, 1.0 / self.n_particles)
        self.resamples += 1

    def transition_innings(self) -> None:
        """Innings break: scoring carries with drift, wicket resets."""
        self.particles[:, 0] = self.particles[:, 0] + self.rng.normal(
            0.0, self.drift_sd, size=self.n_particles
        )
        self.particles[:, 1] = self.rng.normal(0.0, self.prior_sd[1], size=self.n_particles)
        self.innings_number += 1

    def reset(self) -> None:
        """Full reset to the prior (feed regression / new match)."""
        self._reset_to_prior()
        self.balls_observed = 0
        self.innings_number = 1
        self.resamples = 0


class FactorPredictor:
    """Wrap a batch predictor, adjusting probabilities by latent factors.

    ``factors`` is either a constant ``(2,)`` pair applied to every row
    (used for exact DP at the posterior mean) or an ``(n_sims, 2)``
    array with one factor pair per simulation row; ``active_idx``
    selects the rows being predicted, matching the simulator protocol.
    """

    def __init__(self, base_predictor: Any, factors: np.ndarray, match_format: str = "T20") -> None:
        self.base_predictor = base_predictor
        self.match_format = match_format
        self.factors = np.asarray(factors, dtype=np.float64)
        if self.factors.shape == (2,):
            self._constant = True
        elif self.factors.ndim == 2 and self.factors.shape[1] == 2:
            self._constant = False
        else:
            raise ValueError("factors must have shape (2,) or (n_sims, 2)")

    def prepare(self, contexts: Any) -> None:
        prepare = getattr(self.base_predictor, "prepare", None)
        if prepare is not None:
            prepare(contexts)

    def predict(self, state: Any, active_idx: np.ndarray) -> np.ndarray:
        base = self.base_predictor.predict(state, active_idx)
        if self._constant:
            factors = np.broadcast_to(self.factors, (len(active_idx), 2))
        else:
            factors = self.factors[np.asarray(active_idx)]
        return adjust_probabilities(base, factors, self.match_format)
