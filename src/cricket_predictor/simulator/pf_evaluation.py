"""Particle-filter constant fitting and gate evaluation (Milestones 10/12).

The production filter is a bootstrap particle filter; evaluation uses
deterministic Gauss-Hermite quadrature particles (11 x 11), the limit
the production filter approximates, with exact adjusted probabilities
and predict-before-update sequencing within each match. The scoring
factor carries across the innings break (variance inflated by the
drift), the wicket factor resets to the prior.

Fitting (2024 only, mirroring Milestone 10):

- Loadings: ridge-regularised empirical-Bayes marginal likelihood
  around the hand-set/T20 loadings (ridge 10 on the deviation), prior
  scales fixed at the candidate values.
- Prior scales and drift: selected by sequential replay log loss on
  2024 over a small predeclared grid.

Gate (2025, held out, predeclared): ship enabled only if the
match-level bootstrap 95% CI for (filtered - static) next-ball log
loss is entirely below 0 and binned ECE does not worsen by more than
0.002 absolute. 2026 is never loaded.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

from cricket_predictor.evaluation.metrics import (
    OUTCOME_CLASSES,
    bootstrap_log_loss_diff,
    encode_outcomes,
    summarise,
)
from cricket_predictor.simulator.particle_filter import LOADINGS

QUADRATURE_NODES = 11


def _quadrature(prior_sd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Hermite nodes/weights for a 2-D independent normal prior."""

    x, w = np.polynomial.hermite_e.hermegauss(QUADRATURE_NODES)
    w = w / w.sum()
    nodes = np.array(
        [[x[i] * prior_sd[0], x[j] * prior_sd[1]] for i in range(len(x)) for j in range(len(x))]
    )
    weights = np.array([w[i] * w[j] for i in range(len(x)) for j in range(len(x))])
    return nodes, weights


def load_predictions(path: str, prefix: str) -> dict[str, Any]:
    """Base probabilities + outcomes from a trainer predictions parquet."""

    frame = pl.read_parquet(path).sort(
        ["match_date", "match_id", "innings_index"], maintain_order=True
    )
    columns = [f"{prefix}_p_{outcome}" for outcome in OUTCOME_CLASSES]
    return {
        "frame": frame,
        "probs": frame.select(columns).to_numpy().astype(np.float64),
        "y": encode_outcomes(frame["label_outcome_class"].to_list()),
        "match_ids": frame["match_id"].to_numpy(),
        "innings": frame["innings_index"].to_numpy().astype(int),
        "competitions": frame["competition_id"].to_numpy(),
    }


def quadrature_replay(
    probs: np.ndarray,
    y: np.ndarray,
    match_ids: np.ndarray,
    innings: np.ndarray,
    *,
    loadings: np.ndarray,
    prior_sd: np.ndarray,
    drift_sd: float,
) -> np.ndarray:
    """Filtered next-ball probabilities, predict-before-update per match."""

    nodes, prior_weights = _quadrature(prior_sd)
    # Adjusted probabilities depend only on (base, node): compute the
    # log-shift once per distinct node set via adjust on the fly per ball
    # is wasteful; precompute shifts = nodes @ loadings (121 x 10).
    shifts = nodes @ loadings
    log_base = np.log(np.clip(probs, 1e-300, None))
    filtered = np.empty_like(probs)
    boundaries = np.flatnonzero(match_ids[1:] != match_ids[:-1]) + 1
    starts = np.concatenate([[0], boundaries])
    ends = np.concatenate([boundaries, [len(y)]])
    for start, end in zip(starts.tolist(), ends.tolist(), strict=True):
        weights = prior_weights.copy()
        current_innings = innings[start]
        for i in range(start, end):
            if innings[i] != current_innings:
                # Innings break: wicket factor resets; scoring marginal
                # carries with drift-variance inflation of its nodes.
                current_innings = innings[i]
                scoring_marginal = weights.reshape(QUADRATURE_NODES, QUADRATURE_NODES).sum(axis=1)
                if drift_sd > 0:
                    # Convolve the scoring marginal with N(0, drift_sd^2)
                    # on the fixed quadrature grid (drift-variance
                    # inflation across the innings break).
                    scoring_nodes = nodes[::QUADRATURE_NODES, 0]
                    kernel = np.exp(
                        -0.5 * ((scoring_nodes[:, None] - scoring_nodes[None, :]) / drift_sd) ** 2
                    )
                    kernel = kernel / kernel.sum(axis=0, keepdims=True)
                    scoring_marginal = kernel @ scoring_marginal
                    scoring_marginal = scoring_marginal / scoring_marginal.sum()
                wicket_prior = prior_weights.reshape(QUADRATURE_NODES, QUADRATURE_NODES)[0]
                wicket_prior = wicket_prior / wicket_prior.sum()
                weights = np.outer(scoring_marginal, wicket_prior).ravel()
                weights = weights / weights.sum()
            log_adj = log_base[i][None, :] + shifts
            log_adj = log_adj - log_adj.max(axis=1, keepdims=True)
            adj = np.exp(log_adj)
            adj = adj / adj.sum(axis=1, keepdims=True)
            predictive = weights @ adj
            filtered[i] = predictive / predictive.sum()
            weights = weights * np.clip(adj[:, y[i]], 1e-300, None)
            total = weights.sum()
            weights = weights / total if total > 0 else prior_weights.copy()
    return filtered


def _log_loss(y: np.ndarray, probs: np.ndarray) -> float:
    return float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-300, None)).mean())


def fit_loadings_eb(
    probs: np.ndarray,
    y: np.ndarray,
    match_ids: np.ndarray,
    innings: np.ndarray,
    *,
    prior_sd: np.ndarray,
    ridge: float = 10.0,
    reference: np.ndarray | None = None,
) -> np.ndarray:
    """Ridge-regularised empirical-Bayes loadings by marginal likelihood.

    Each innings is treated as an independent draw of both factors for
    the marginal likelihood (the sequential replay, not this fit,
    decides prior scales and the gate). Optimised with L-BFGS-B and an
    analytic gradient.
    """

    from scipy.optimize import minimize

    reference = LOADINGS if reference is None else reference
    nodes, prior_weights = _quadrature(prior_sd)
    log_base = np.log(np.clip(probs, 1e-300, None))
    # Group row indices by (match, innings).
    groups: list[np.ndarray] = []
    boundaries = (
        np.flatnonzero((match_ids[1:] != match_ids[:-1]) | (innings[1:] != innings[:-1])) + 1
    )
    starts = np.concatenate([[0], boundaries])
    ends = np.concatenate([boundaries, [len(y)]])
    for start, end in zip(starts.tolist(), ends.tolist(), strict=True):
        groups.append(np.arange(start, end))

    def objective(flat: np.ndarray) -> tuple[float, np.ndarray]:
        loadings = flat.reshape(2, len(OUTCOME_CLASSES))
        shifts = nodes @ loadings  # (nodes, classes)
        total_nll = 0.0
        grad = np.zeros_like(loadings)
        for rows in groups:
            # log adj prob of observed outcome: (balls, nodes)
            log_adj = log_base[rows][:, None, :] + shifts[None, :, :]
            log_adj = log_adj - log_adj.max(axis=2, keepdims=True)
            adj = np.exp(log_adj)
            adj = adj / adj.sum(axis=2, keepdims=True)
            observed = adj[np.arange(len(rows)), :, y[rows]]  # (balls, nodes)
            log_lik_nodes = np.log(np.clip(observed, 1e-300, None)).sum(axis=0)
            joint = np.log(prior_weights) + log_lik_nodes
            joint_max = joint.max()
            posterior = np.exp(joint - joint_max)
            posterior = posterior / posterior.sum()
            total_nll -= joint_max + np.log(np.exp(joint - joint_max).sum())
            # d(-loglik)/dL[k, c] = sum_balls sum_nodes post *
            #   node_k * (adj[b, node, c] - 1[c == y_b])
            one_hot = np.zeros((len(rows), len(OUTCOME_CLASSES)))
            one_hot[np.arange(len(rows)), y[rows]] = 1.0
            diff = adj - one_hot[:, None, :]  # (balls, nodes, classes)
            grad += np.einsum("nk,bnc,n->kc", nodes, diff, posterior)
        deviation = loadings - reference
        total_nll += 0.5 * ridge * float((deviation**2).sum())
        grad += ridge * deviation
        return total_nll, grad.ravel()

    result = minimize(
        objective,
        reference.ravel().copy(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 200},
    )
    return result.x.reshape(2, len(OUTCOME_CLASSES))


def select_prior_scales(
    probs: np.ndarray,
    y: np.ndarray,
    match_ids: np.ndarray,
    innings: np.ndarray,
    *,
    loadings: np.ndarray,
    grid: tuple[tuple[float, float, float], ...] = (
        (0.02, 0.06, 0.005),
        (0.03, 0.09, 0.01),
        (0.04, 0.12, 0.01),
        (0.05, 0.12, 0.01),
        (0.04, 0.16, 0.01),
        (0.06, 0.16, 0.02),
        (0.03, 0.12, 0.005),
        (0.05, 0.09, 0.01),
    ),
) -> dict[str, Any]:
    """Sequential-replay selection of (scoring SD, wicket SD, drift)."""

    static = _log_loss(y, probs)
    results = []
    for scoring_sd, wicket_sd, drift_sd in grid:
        filtered = quadrature_replay(
            probs,
            y,
            match_ids,
            innings,
            loadings=loadings,
            prior_sd=np.array([scoring_sd, wicket_sd]),
            drift_sd=drift_sd,
        )
        results.append(
            {
                "scoring_sd": scoring_sd,
                "wicket_sd": wicket_sd,
                "drift_sd": drift_sd,
                "log_loss": _log_loss(y, filtered),
            }
        )
    best = min(results, key=lambda r: r["log_loss"])
    return {"static_log_loss": static, "grid": results, "best": best}


def pf_gate(
    probs: np.ndarray,
    y: np.ndarray,
    match_ids: np.ndarray,
    innings: np.ndarray,
    *,
    loadings: np.ndarray,
    prior_sd: np.ndarray,
    drift_sd: float,
    runs: np.ndarray | None = None,
) -> dict[str, Any]:
    """Predeclared 2025 gate: bootstrap CI below 0, ECE not worse."""

    filtered = quadrature_replay(
        probs, y, match_ids, innings, loadings=loadings, prior_sd=prior_sd, drift_sd=drift_sd
    )
    boot = bootstrap_log_loss_diff(y, filtered, probs, match_ids)
    mean_runs = np.zeros(len(OUTCOME_CLASSES))
    static_metrics = summarise(y, probs, runs if runs is not None else np.zeros(len(y)), mean_runs)
    filtered_metrics = summarise(
        y, filtered, runs if runs is not None else np.zeros(len(y)), mean_runs
    )
    ece_diff = filtered_metrics["binned_ece"] - static_metrics["binned_ece"]
    passed = bool(boot["ci_95_high"] < 0 and ece_diff <= 0.002)
    return {
        "static_log_loss": static_metrics["log_loss"],
        "filtered_log_loss": filtered_metrics["log_loss"],
        "diff": filtered_metrics["log_loss"] - static_metrics["log_loss"],
        "bootstrap": boot,
        "static_ece": static_metrics["binned_ece"],
        "filtered_ece": filtered_metrics["binned_ece"],
        "ece_diff": ece_diff,
        "passed": passed,
        "n_deliveries": int(len(y)),
        "n_matches": int(len(set(match_ids.tolist()))),
    }
