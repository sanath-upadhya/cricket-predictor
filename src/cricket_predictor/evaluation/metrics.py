"""Evaluation metrics for next-ball outcome distributions.

All functions take probabilities aligned to ``OUTCOME_CLASSES`` order and
integer class indices for the observed outcomes. They are pure NumPy so they
can be unit-tested on known probabilities without training any model.
"""

from __future__ import annotations

import numpy as np

OUTCOME_CLASSES: tuple[str, ...] = (
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "wicket",
    "wide",
    "no_ball",
)

_EPS = 1e-15


def encode_outcomes(labels: list[str] | np.ndarray) -> np.ndarray:
    """Map outcome-class strings to indices in ``OUTCOME_CLASSES`` order."""
    index = {name: i for i, name in enumerate(OUTCOME_CLASSES)}
    unknown = sorted({str(label) for label in labels} - set(index))
    if unknown:
        raise ValueError(f"Unknown outcome classes: {unknown}")
    return np.array([index[str(label)] for label in labels], dtype=np.int64)


def align_probabilities(proba: np.ndarray, model_classes: list[str] | np.ndarray) -> np.ndarray:
    """Reorder model probabilities to ``OUTCOME_CLASSES``, filling missing with 0.

    Rows are renormalised so they sum to 1 even if the model never saw some
    class in training.
    """
    proba = np.asarray(proba, dtype=np.float64)
    aligned = np.zeros((proba.shape[0], len(OUTCOME_CLASSES)), dtype=np.float64)
    index = {name: i for i, name in enumerate(OUTCOME_CLASSES)}
    for j, name in enumerate(model_classes):
        if str(name) not in index:
            raise ValueError(f"Unknown model class: {name!r}")
        aligned[:, index[str(name)]] = proba[:, j]
    totals = aligned.sum(axis=1, keepdims=True)
    if np.any(totals <= 0):
        raise ValueError("Probability rows must have positive total mass")
    return aligned / totals


def log_loss(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Mean negative log probability of the observed outcome."""
    proba = np.clip(np.asarray(proba, dtype=np.float64), _EPS, 1.0)
    picked = proba[np.arange(len(y_true)), y_true]
    return float(-np.mean(np.log(picked)))


def brier_binary(y_binary: np.ndarray, p_event: np.ndarray) -> float:
    """Brier score for a binary event: mean squared probability error."""
    return float(np.mean((np.asarray(p_event, dtype=np.float64) - y_binary) ** 2))


def calibration_by_class(y_true: np.ndarray, proba: np.ndarray) -> list[dict]:
    """Predicted mean vs observed rate for every outcome class."""
    rows = []
    for i, name in enumerate(OUTCOME_CLASSES):
        predicted = float(np.mean(proba[:, i]))
        observed = float(np.mean(y_true == i))
        rows.append(
            {
                "outcome": name,
                "predicted_mean": predicted,
                "observed_rate": observed,
                "abs_error": abs(predicted - observed),
            }
        )
    return rows


def binned_ece(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> float:
    """Mean over classes of the binned expected calibration error.

    For each class, predictions are grouped into ``n_bins`` equal-width bins
    over [0, 1]; the class ECE is the count-weighted mean absolute gap
    between mean predicted probability and observed frequency per bin.
    """
    class_eces = []
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for i in range(len(OUTCOME_CLASSES)):
        p = proba[:, i]
        y = (y_true == i).astype(np.float64)
        bin_ids = np.minimum(np.digitize(p, edges[1:-1]), n_bins - 1)
        ece = 0.0
        for b in range(n_bins):
            mask = bin_ids == b
            if mask.any():
                ece += mask.mean() * abs(p[mask].mean() - y[mask].mean())
        class_eces.append(ece)
    return float(np.mean(class_eces))


def expected_runs_rmse(
    proba: np.ndarray,
    runs_total: np.ndarray,
    conditional_mean_runs: np.ndarray,
) -> float:
    """RMSE of expected total runs vs actual total runs for the delivery.

    ``conditional_mean_runs`` is the train-only mean of ``label_runs_total``
    within each outcome class, so a predicted distribution maps to expected
    runs without using validation outcomes.
    """
    expected = proba @ np.asarray(conditional_mean_runs, dtype=np.float64)
    return float(np.sqrt(np.mean((expected - np.asarray(runs_total, dtype=np.float64)) ** 2)))


def summarise(
    y_true: np.ndarray,
    proba: np.ndarray,
    runs_total: np.ndarray,
    conditional_mean_runs: np.ndarray,
) -> dict:
    """Headline metric bundle for one model on one evaluation set."""
    wicket_idx = OUTCOME_CLASSES.index("wicket")
    boundary_idx = [OUTCOME_CLASSES.index("4"), OUTCOME_CLASSES.index("6")]
    calibration = calibration_by_class(y_true, proba)
    return {
        "log_loss": log_loss(y_true, proba),
        "brier_wicket": brier_binary((y_true == wicket_idx).astype(float), proba[:, wicket_idx]),
        "brier_boundary": brier_binary(
            np.isin(y_true, boundary_idx).astype(float), proba[:, boundary_idx].sum(axis=1)
        ),
        "mean_abs_calibration_error": float(np.mean([r["abs_error"] for r in calibration])),
        "binned_ece": binned_ece(y_true, proba),
        "expected_runs_rmse": expected_runs_rmse(proba, runs_total, conditional_mean_runs),
        "calibration_by_class": calibration,
    }


def bootstrap_log_loss_diff(
    y_true: np.ndarray,
    proba_model: np.ndarray,
    proba_reference: np.ndarray,
    match_ids: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict:
    """Match-level bootstrap CI for (model log loss - reference log loss).

    Whole matches are resampled with replacement, never individual balls,
    because deliveries within a match are correlated. Negative differences
    mean the model beats the reference.
    """
    eps = _EPS
    per_ball_diff = (
        -np.log(np.clip(proba_model, eps, 1.0))[np.arange(len(y_true)), y_true]
        + np.log(np.clip(proba_reference, eps, 1.0))[np.arange(len(y_true)), y_true]
    )
    unique_matches, inverse = np.unique(match_ids, return_inverse=True)
    match_diff_sum = np.bincount(inverse, weights=per_ball_diff)
    match_counts = np.bincount(inverse).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(unique_matches), size=(n_resamples, len(unique_matches)))
    resampled = match_diff_sum[draws].sum(axis=1) / match_counts[draws].sum(axis=1)
    return {
        "mean_diff": float(per_ball_diff.mean()),
        "ci_95_low": float(np.percentile(resampled, 2.5)),
        "ci_95_high": float(np.percentile(resampled, 97.5)),
        "prob_diff_below_zero": float(np.mean(resampled < 0)),
        "n_matches": int(len(unique_matches)),
        "n_resamples": int(n_resamples),
    }
