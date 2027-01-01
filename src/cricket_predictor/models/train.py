"""Milestone 3: baselines, logistic regression and LightGBM.

Evaluation protocol (PLAN.md Section 7, strict):

- Train: seasons before 2025. Validation: the 2025 season only.
- The 2026 season is the final test set and stays untouched until design
  freeze: the CLI filters ``season_start_year <= 2025`` in the lazy scan, so
  2026 rows are never even loaded by this milestone.
- Super-over deliveries are excluded from training and evaluation: they are
  a different scoring environment (a handful of balls with fielding
  restrictions and no innings context) and would distort both.
- Target: the 10-class simplified outcome (0-6, wicket, wide, no_ball) for
  comparability with the initial audit. The conditional-head target of
  PLAN.md Section 5 (delivery type -> wicket -> runs) is deferred.

Hyperparameters are fixed a priori. Nothing is tuned on the validation
season, and LightGBM uses a fixed number of rounds rather than early
stopping on validation, which would contaminate it.
"""

from __future__ import annotations

import json
import logging
import pickle
import time
from pathlib import Path

import numpy as np
import polars as pl

from cricket_predictor.evaluation.metrics import (
    OUTCOME_CLASSES,
    align_probabilities,
    bootstrap_log_loss_diff,
    encode_outcomes,
    summarise,
)
from cricket_predictor.features import FEATURE_COLUMNS
from cricket_predictor.features.build import TEST_EXTRA_COLUMNS
from cricket_predictor.logs import log_event

logger = logging.getLogger("cricket_predictor.models")

TRAIN_MAX_SEASON = 2024
VALIDATION_SEASON = 2025
SEED = 42

# ---------------------------------------------------------------------------
# Feature groups for ablations. Every FEATURE_COLUMNS entry belongs to
# exactly one group, except EXCLUDED_FEATURES which are never model inputs.
# ---------------------------------------------------------------------------

# Constant (always false) once super-over rows are excluded, so it carries
# no signal and is dropped from every model. TEST_EXTRA_COLUMNS are
# multi-day context (Milestone 13): constant defaults in limited-overs
# builds, selected explicitly only by the Test model (models.pooled).
EXCLUDED_FEATURES: tuple[str, ...] = ("is_super_over", *TEST_EXTRA_COLUMNS)

_CAREER_PREFIXES = (
    "batter_career_",
    "batter_days_since_",
    "batter_matches_prev_",
    "bowler_career_",
    "bowler_days_since_",
    "bowler_matches_prev_",
)
_FORM_MARKER = "_form_"
_MATCHUP_PREFIX = "matchup_"
_VENUE_TEAM_PREFIXES = (
    "venue_prior_",
    "batting_team_prior_",
    "bowling_team_prior_",
)


# Milestone 14 families, each its own ablation group so a family can be
# gated per format (PROTOCOL.md). rem_* splits batting/bowling so each
# half can ship independently.
BASE_FEATURE_GROUPS: tuple[str, ...] = (
    "state",
    "career",
    "form",
    "matchup",
    "venue_team",
)
M14_FEATURE_GROUPS: tuple[str, ...] = (
    "remaining_bat",
    "remaining_bowl",
    "experience",
    "venue_physics",
    "attributes",
    "age",
)


def feature_group(column: str) -> str:
    """Assign a feature column to exactly one ablation group."""
    if column in EXCLUDED_FEATURES:
        return "excluded"
    if column.startswith("rem_bat_"):
        return "remaining_bat"
    if column.startswith("rem_bowl_"):
        return "remaining_bowl"
    if column.startswith("exp_"):
        return "experience"
    if column.startswith("venue_altitude_") or column == "venue_coord_precision":
        return "venue_physics"
    if column.startswith("attr_"):
        return "attributes"
    if column.startswith("age_"):
        return "age"
    if column.startswith(_VENUE_TEAM_PREFIXES):
        return "venue_team"
    if column.startswith(_MATCHUP_PREFIX):
        return "matchup"
    if _FORM_MARKER in column:
        return "form"
    if column.startswith(_CAREER_PREFIXES):
        return "career"
    # Everything else is match state: season/era, innings/over/phase, score
    # and chase state, toss, teams, and current-match batter/bowler state.
    return "state"


FEATURE_GROUPS: dict[str, list[str]] = {
    group: [c for c in FEATURE_COLUMNS if feature_group(c) == group]
    for group in (*BASE_FEATURE_GROUPS, *M14_FEATURE_GROUPS, "excluded")
}

# Cumulative ablation ladder. The final step adds the last group, so it is
# identical to the full feature set; the full M3 model is reused for it.
ABLATION_LADDER: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("state only", ("state",)),
    ("+ career", ("state", "career")),
    ("+ recent form", ("state", "career", "form")),
    ("+ matchup", ("state", "career", "form", "matchup")),
    ("+ venue/team (shipped-equivalent)", BASE_FEATURE_GROUPS),
    ("+ remaining batting", (*BASE_FEATURE_GROUPS, "remaining_bat")),
    ("+ remaining bowling", (*BASE_FEATURE_GROUPS, "remaining_bat", "remaining_bowl")),
    (
        "+ experience/workload",
        (*BASE_FEATURE_GROUPS, "remaining_bat", "remaining_bowl", "experience"),
    ),
    (
        "+ venue physics",
        (*BASE_FEATURE_GROUPS, "remaining_bat", "remaining_bowl", "experience", "venue_physics"),
    ),
    (
        "+ attributes/age (full)",
        (*BASE_FEATURE_GROUPS, *M14_FEATURE_GROUPS),
    ),
)

MODEL_FEATURE_COLUMNS: list[str] = [c for c in FEATURE_COLUMNS if c not in EXCLUDED_FEATURES]

# Pre-Milestone-14 shipped feature set: the reference arm for M14 family
# ablations (columns_for_groups(BASE_FEATURE_GROUPS) in FEATURE order).
SHIPPED_FEATURE_COLUMNS: list[str] = [
    c for c in MODEL_FEATURE_COLUMNS if feature_group(c) in BASE_FEATURE_GROUPS
]


def columns_for_groups(groups: tuple[str, ...]) -> list[str]:
    """Feature columns for a set of ablation groups, in FEATURE_COLUMNS order."""
    wanted = set(groups)
    return [c for c in MODEL_FEATURE_COLUMNS if feature_group(c) in wanted]


# ---------------------------------------------------------------------------
# Chronological split
# ---------------------------------------------------------------------------


def split_train_validation(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split into pre-2025 train and 2025 validation.

    Calendar-year split on ``match_date`` when available (Milestone 8 pooled
    competitions have seasons straddling the new year, e.g. BBL 2024/25);
    IPL rows are unaffected. Super-over rows and anything from 2026 on are
    dropped, so the sealed final test can never enter through this path.
    """
    if df.schema.get("match_date") in (pl.Date, pl.Datetime):
        year = pl.col("match_date").dt.year()
    else:
        year = pl.col("season_start_year")
    eligible = df.filter((year <= VALIDATION_SEASON) & (~pl.col("is_super_over")))
    train = eligible.filter(year <= TRAIN_MAX_SEASON)
    validation = eligible.filter(year == VALIDATION_SEASON)
    if train.height == 0 or validation.height == 0:
        raise ValueError("Train and validation splits must both be non-empty")
    return train, validation


# ---------------------------------------------------------------------------
# M0 / M1 distribution baselines
# ---------------------------------------------------------------------------


class GlobalDistribution:
    """M0: smoothed global outcome distribution from training rows only."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.probabilities_: np.ndarray | None = None

    def fit(self, y: np.ndarray) -> GlobalDistribution:
        counts = np.bincount(y, minlength=len(OUTCOME_CLASSES)).astype(np.float64)
        smoothed = counts + self.alpha
        self.probabilities_ = smoothed / smoothed.sum()
        return self

    def predict_proba(self, n_rows: int) -> np.ndarray:
        assert self.probabilities_ is not None
        return np.tile(self.probabilities_, (n_rows, 1))


class PhaseDistribution:
    """M1: smoothed outcome distribution per phase, global fallback."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.global_ = GlobalDistribution(alpha)
        self.by_phase_: dict[str, np.ndarray] = {}

    def fit(self, phases: list[str], y: np.ndarray) -> PhaseDistribution:
        self.global_.fit(y)
        for phase in sorted(set(phases)):
            mask = np.array([p == phase for p in phases])
            counts = np.bincount(y[mask], minlength=len(OUTCOME_CLASSES)).astype(np.float64)
            smoothed = counts + self.alpha
            self.by_phase_[phase] = smoothed / smoothed.sum()
        return self

    def predict_proba(self, phases: list[str]) -> np.ndarray:
        assert self.global_.probabilities_ is not None
        return np.vstack(
            [self.by_phase_.get(phase, self.global_.probabilities_) for phase in phases]
        )


# ---------------------------------------------------------------------------
# Feature encoding. All statistics/categories are fit on train only.
# ---------------------------------------------------------------------------


def _is_categorical(df: pl.DataFrame, column: str) -> bool:
    return df.schema[column] in (pl.String, pl.Categorical)


class OneHotFeatureEncoder:
    """Numeric median-impute + standardise; categorical one-hot.

    Categories rarer than ``min_frequency`` in train, and any unseen
    category at predict time, fall into a shared ``__other__`` bucket.
    Used for logistic regression (M2).
    """

    def __init__(self, columns: list[str], min_frequency: int = 100) -> None:
        self.columns = columns
        self.min_frequency = min_frequency
        self.numeric_columns: list[str] = []
        self.categorical_columns: list[str] = []
        self.medians_: dict[str, float] = {}
        self.means_: dict[str, float] = {}
        self.stds_: dict[str, float] = {}
        self.categories_: dict[str, list[str]] = {}
        self.feature_names_: list[str] = []

    def fit(self, df: pl.DataFrame) -> OneHotFeatureEncoder:
        for column in self.columns:
            if _is_categorical(df, column):
                self.categorical_columns.append(column)
                counts = df[column].value_counts()
                frequent = [
                    str(row[column])
                    for row in counts.iter_rows(named=True)
                    if row["count"] >= self.min_frequency and row[column] is not None
                ]
                self.categories_[column] = sorted(frequent)
            else:
                self.numeric_columns.append(column)
                values = df[column].cast(pl.Float64).to_numpy()
                finite = values[~np.isnan(values)]
                self.medians_[column] = float(np.median(finite)) if finite.size else 0.0
                filled = np.where(np.isnan(values), self.medians_[column], values)
                self.means_[column] = float(filled.mean())
                std = float(filled.std())
                self.stds_[column] = std if std > 0 else 1.0
        self.feature_names_ = list(self.numeric_columns) + [
            f"{column}={category}"
            for column in self.categorical_columns
            for category in [*self.categories_[column], "__other__"]
        ]
        return self

    def transform(self, df: pl.DataFrame) -> np.ndarray:
        """Encoded matrix (float32; pooled training rows number in millions)."""
        blocks: list[np.ndarray] = []
        if self.numeric_columns:
            numeric = np.empty((df.height, len(self.numeric_columns)), dtype=np.float32)
            for j, c in enumerate(self.numeric_columns):
                values = df[c].cast(pl.Float64).to_numpy()
                filled = np.where(np.isnan(values), self.medians_[c], values)
                numeric[:, j] = (filled - self.means_[c]) / self.stds_[c]
            blocks.append(numeric)
        for column in self.categorical_columns:
            categories = self.categories_[column]
            mapping = {category: i for i, category in enumerate(categories)}
            codes = (
                df[column]
                .cast(pl.String)
                .replace_strict(mapping, default=len(categories), return_dtype=pl.Int64)
                .to_numpy()
            )
            one_hot = np.zeros((df.height, len(categories) + 1), dtype=np.float32)
            one_hot[np.arange(df.height), codes] = 1.0
            blocks.append(one_hot)
        if not blocks:
            return np.empty((df.height, 0), dtype=np.float32)
        return np.hstack(blocks).astype(np.float32, copy=False)


class CategoricalCodeEncoder:
    """Numeric passthrough (NaN preserved); categorical integer codes.

    Unseen categories encode as -1. Used for LightGBM (M3), which handles
    missing values and categorical splits natively.
    """

    def __init__(self, columns: list[str]) -> None:
        self.columns = columns
        self.categorical_columns: list[str] = []
        self.categories_: dict[str, list[str]] = {}

    @property
    def categorical_indices(self) -> list[int]:
        return [self.columns.index(c) for c in self.categorical_columns]

    def fit(self, df: pl.DataFrame) -> CategoricalCodeEncoder:
        for column in self.columns:
            if _is_categorical(df, column):
                self.categorical_columns.append(column)
                self.categories_[column] = sorted(
                    {str(v) for v in df[column].drop_nulls().unique().to_list()}
                )
        return self

    def transform(self, df: pl.DataFrame) -> np.ndarray:
        matrix = np.empty((df.height, len(self.columns)), dtype=np.float64)
        for j, column in enumerate(self.columns):
            if column in self.categories_:
                index = {category: i for i, category in enumerate(self.categories_[column])}
                matrix[:, j] = [index.get(str(v), -1) for v in df[column].to_list()]
            else:
                matrix[:, j] = df[column].cast(pl.Float64).to_numpy()
        return matrix


# ---------------------------------------------------------------------------
# M2 / M3 model wrappers. Hyperparameters fixed a priori; no validation
# tuning and no early stopping on validation.
# ---------------------------------------------------------------------------

LOGISTIC_PARAMS = {"C": 0.5, "max_iter": 500, "solver": "lbfgs"}
LIGHTGBM_PARAMS = {
    "n_estimators": 400,
    "learning_rate": 0.06,
    "num_leaves": 63,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "random_state": SEED,
}


class LogisticModel:
    """M2: multinomial logistic regression on encoded features.

    Player identity is not one-hot encoded: career/form rate features
    already encode player level, and sparse player-ID effects are deferred
    to the neural embeddings of Milestone 4.
    """

    def __init__(self, columns: list[str]) -> None:
        self.columns = columns
        self.encoder = OneHotFeatureEncoder(columns)
        self.classifier = None

    def fit(self, df: pl.DataFrame, y: np.ndarray) -> LogisticModel:
        import inspect

        from sklearn.linear_model import LogisticRegression

        matrix = self.encoder.fit(df).transform(df)
        params = dict(LOGISTIC_PARAMS)
        if "alpha" in inspect.signature(LogisticRegression).parameters:
            # scikit-learn >= 1.10 deprecates C in favour of alpha = 1 / C.
            params["alpha"] = 1.0 / params.pop("C")
        self.classifier = LogisticRegression(**params)
        # Cap BLAS threads: unbounded thread pools thrash badly on
        # CPU-quota-limited machines without speeding up lbfgs.
        from threadpoolctl import threadpool_limits

        with threadpool_limits(limits=4):
            self.classifier.fit(matrix, y)
        return self

    def predict_proba(self, df: pl.DataFrame) -> np.ndarray:
        assert self.classifier is not None
        proba = self.classifier.predict_proba(self.encoder.transform(df))
        classes = [OUTCOME_CLASSES[int(c)] for c in self.classifier.classes_]
        return align_probabilities(proba, classes)


class LightGBMModel:
    """M3: LightGBM multiclass with native categorical handling."""

    def __init__(self, columns: list[str]) -> None:
        self.columns = columns
        self.encoder = CategoricalCodeEncoder(columns)
        self.classifier = None

    def fit(self, df: pl.DataFrame, y: np.ndarray) -> LightGBMModel:
        from lightgbm import LGBMClassifier

        matrix = self.encoder.fit(df).transform(df)
        self.classifier = LGBMClassifier(
            objective="multiclass",
            num_class=len(OUTCOME_CLASSES),
            n_jobs=4,
            verbose=-1,
            deterministic=True,
            force_row_wise=True,
            **LIGHTGBM_PARAMS,
        )
        self.classifier.fit(matrix, y, categorical_feature=self.encoder.categorical_indices)
        return self

    def predict_proba(self, df: pl.DataFrame) -> np.ndarray:
        assert self.classifier is not None
        proba = self.classifier.predict_proba(self.encoder.transform(df))
        classes = [OUTCOME_CLASSES[int(c)] for c in self.classifier.classes_]
        return align_probabilities(proba, classes)


# ---------------------------------------------------------------------------
# Training run + report
# ---------------------------------------------------------------------------


def conditional_mean_runs(train: pl.DataFrame, y_train: np.ndarray) -> np.ndarray:
    """Train-only mean total runs within each outcome class."""
    runs = train["label_runs_total"].to_numpy().astype(np.float64)
    means = np.zeros(len(OUTCOME_CLASSES), dtype=np.float64)
    for i in range(len(OUTCOME_CLASSES)):
        mask = y_train == i
        means[i] = runs[mask].mean() if mask.any() else 0.0
    return means


def train_all(train: pl.DataFrame, validation: pl.DataFrame) -> dict:
    """Train M0-M3 plus LightGBM ablations; return metrics and predictions."""
    y_train = encode_outcomes(train["label_outcome_class"].to_list())
    y_val = encode_outcomes(validation["label_outcome_class"].to_list())
    runs_val = validation["label_runs_total"].to_numpy().astype(np.float64)
    mean_runs = conditional_mean_runs(train, y_train)
    match_ids = np.array(validation["match_id"].to_list())

    models: dict[str, object] = {}
    predictions: dict[str, np.ndarray] = {}
    runtimes: dict[str, float] = {}

    def record(name: str, model: object, proba: np.ndarray, started: float) -> None:
        models[name] = model
        predictions[name] = proba
        runtimes[name] = time.monotonic() - started
        log_event(logger, logging.INFO, "job.progress", f"{name}: trained in {runtimes[name]:.1f}s")

    started = time.monotonic()
    m0 = GlobalDistribution().fit(y_train)
    record("M0 global", m0, m0.predict_proba(validation.height), started)

    started = time.monotonic()
    m1 = PhaseDistribution().fit(train["phase"].to_list(), y_train)
    record("M1 phase-only", m1, m1.predict_proba(validation["phase"].to_list()), started)

    started = time.monotonic()
    m2 = LogisticModel(MODEL_FEATURE_COLUMNS).fit(train, y_train)
    record("M2 logistic", m2, m2.predict_proba(validation), started)

    ablation_results = []
    full_lightgbm = None
    for label, groups in ABLATION_LADDER:
        columns = columns_for_groups(groups)
        started = time.monotonic()
        model = LightGBMModel(columns).fit(train, y_train)
        proba = model.predict_proba(validation)
        elapsed = time.monotonic() - started
        metrics = summarise(y_val, proba, runs_val, mean_runs)
        log_event(
            logger,
            logging.INFO,
            "job.progress",
            f"LightGBM ablation '{label}': trained in {elapsed:.1f}s",
        )
        ablation_results.append(
            {
                "ablation": label,
                "groups": list(groups),
                "n_features": len(columns),
                "log_loss": metrics["log_loss"],
                "brier_wicket": metrics["brier_wicket"],
                "brier_boundary": metrics["brier_boundary"],
                "runtime_seconds": elapsed,
            }
        )
        if groups == ABLATION_LADDER[-1][1]:
            full_lightgbm = (model, proba, elapsed)
    assert full_lightgbm is not None
    model, proba, elapsed = full_lightgbm
    models["M3 LightGBM"] = model
    predictions["M3 LightGBM"] = proba
    runtimes["M3 LightGBM"] = elapsed

    results = {}
    for name, proba in predictions.items():
        metrics = summarise(y_val, proba, runs_val, mean_runs)
        metrics["runtime_seconds"] = runtimes[name]
        if name != "M1 phase-only":
            metrics["bootstrap_vs_m1"] = bootstrap_log_loss_diff(
                y_val, proba, predictions["M1 phase-only"], match_ids
            )
        results[name] = metrics

    return {
        "models": models,
        "predictions": predictions,
        "results": results,
        "ablations": ablation_results,
        "y_validation": y_val,
        "conditional_mean_runs": mean_runs,
    }


def _fmt(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def render_report(
    train: pl.DataFrame,
    validation: pl.DataFrame,
    outcome: dict,
) -> str:
    """Render the committed Milestone 3 report from a real training run."""
    results: dict = outcome["results"]
    m1_log_loss = results["M1 phase-only"]["log_loss"]
    m3 = results["M3 LightGBM"]
    gate_passed = m3["log_loss"] < m1_log_loss
    verdict = (
        f"**Gate passed:** M3 LightGBM log loss {_fmt(m3['log_loss'])} beats the "
        f"phase-only baseline {_fmt(m1_log_loss)} on the same 2025 validation split."
        if gate_passed
        else f"**Gate NOT passed:** M3 LightGBM log loss {_fmt(m3['log_loss'])} does not beat "
        f"the phase-only baseline {_fmt(m1_log_loss)} on the 2025 validation split."
    )

    lines = [
        "# Milestone 3 — Baselines and LightGBM",
        "",
        "Generated by `cricket-predictor train-baselines` from "
        "`data/processed/features.parquet`. Numbers below are from the real run; "
        "regenerate rather than editing by hand.",
        "",
        "## Protocol",
        "",
        f"- Train: seasons before 2025 — {train.height:,} deliveries, "
        f"{train['match_id'].n_unique():,} matches.",
        f"- Validation: 2025 season only — {validation.height:,} deliveries, "
        f"{validation['match_id'].n_unique():,} matches.",
        "- Final test: 2026 season, **untouched** — the training command filters "
        "`season_start_year <= 2025` in the lazy scan, so 2026 rows are never loaded. "
        "It stays sealed until design freeze (PLAN.md Section 7).",
        "- Super-over deliveries are excluded from training and evaluation: a "
        "different scoring environment with no innings context.",
        "- Target: 10-class simplified outcome (`0`-`6`, `wicket`, `wide`, "
        "`no_ball`). The conditional-head target of PLAN.md Section 5 is deferred.",
        "- Hyperparameters are fixed a priori. Nothing was tuned on validation, "
        "and LightGBM uses a fixed number of rounds (no early stopping on "
        "validation, which would contaminate it).",
        "",
        "The initial audit reported M0 = 1.677 and M1 = 1.656 log loss trained "
        "pre-2025 and tested on 2025-26 combined. Those numbers are **not** "
        "directly comparable to the 2025-only validation below, so M0/M1 are "
        "reproduced here on the exact train/validation split and the gate is "
        "beating phase-only on this split. The 2026 season was not touched to "
        "check the relationship.",
        "",
        "## Results (2025 validation, identical rows for every model)",
        "",
        "| Model | Log loss | Δ vs M1 | Brier wicket | Brier boundary | "
        "Mean |cal. error| | Binned ECE | Exp. runs RMSE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("M0 global", "M1 phase-only", "M2 logistic", "M3 LightGBM"):
        r = results[name]
        delta = r["log_loss"] - m1_log_loss
        lines.append(
            f"| {name} | {_fmt(r['log_loss'])} | {delta:+.4f} | "
            f"{_fmt(r['brier_wicket'])} | {_fmt(r['brier_boundary'])} | "
            f"{_fmt(r['mean_abs_calibration_error'])} | {_fmt(r['binned_ece'])} | "
            f"{_fmt(r['expected_runs_rmse'])} |"
        )
    lines += ["", verdict, ""]

    lines += [
        "Match-level bootstrap (1,000 resamples of whole validation matches, "
        "seed 42) for log-loss difference vs M1; negative is better:",
        "",
        "| Model | Mean Δ | 95% CI | P(Δ < 0) |",
        "|---|---:|---:|---:|",
    ]
    for name in ("M0 global", "M2 logistic", "M3 LightGBM"):
        boot = results[name]["bootstrap_vs_m1"]
        lines.append(
            f"| {name} | {boot['mean_diff']:+.4f} | "
            f"[{boot['ci_95_low']:+.4f}, {boot['ci_95_high']:+.4f}] | "
            f"{boot['prob_diff_below_zero']:.3f} |"
        )

    lines += [
        "",
        "## Calibration by outcome class (M3 LightGBM)",
        "",
        "| Outcome | Predicted mean | Observed rate | Abs. error |",
        "|---|---:|---:|---:|",
    ]
    for row in m3["calibration_by_class"]:
        lines.append(
            f"| {row['outcome']} | {_fmt(row['predicted_mean'])} | "
            f"{_fmt(row['observed_rate'])} | {_fmt(row['abs_error'])} |"
        )
    lines += [
        "",
        "Binned ECE is the mean over classes of the count-weighted calibration "
        "gap across 10 equal-width probability bins. Expected-runs RMSE maps "
        "each predicted distribution to expected total runs using train-only "
        "conditional mean runs per outcome class.",
        "",
        "## LightGBM feature-group ablations",
        "",
        "Groups partition the 152 feature columns exactly once "
        "(`is_super_over` is excluded from every model: constant once "
        "super-over rows are dropped). State = match/chase/toss/team context "
        "plus current-match batter/bowler state; career = prior-match career "
        "rates and exposure; form = previous 30/100/300-ball rates; matchup = "
        "batter-vs-bowler history; venue/team = prior venue and team strength. "
        "The last step is the full feature set, so it reuses the M3 model.",
        "",
        "| Ablation | Features | Log loss | Δ vs previous | Brier wicket | Brier boundary |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    previous = None
    for row in outcome["ablations"]:
        delta = "—" if previous is None else f"{row['log_loss'] - previous:+.4f}"
        previous = row["log_loss"]
        lines.append(
            f"| {row['ablation']} | {row['n_features']} | {_fmt(row['log_loss'])} | "
            f"{delta} | {_fmt(row['brier_wicket'])} | {_fmt(row['brier_boundary'])} |"
        )

    lines += [
        "",
        "## Interpretation",
        "",
        "M2 logistic regression is the strongest model on this split "
        f"({_fmt(results['M2 logistic']['log_loss'])}), clearly ahead of M3 "
        f"LightGBM ({_fmt(m3['log_loss'])}), which still passes the gate "
        "against phase-only. The ablations say match state carries most of "
        "the LightGBM signal, career rates add a little, and recent form, "
        "matchup and venue/team features add nothing at these fixed "
        "hyperparameters — the full model is worse than state+career. "
        "LightGBM also over-predicts wickets (see calibration table). The "
        "honest reading is that the fixed-round LightGBM is overfitting "
        "relative to a regularised linear model on largely rate-based "
        "features. Fixing that properly means tuning/calibration on inner "
        "rolling-origin folds within the training seasons — not on the 2025 "
        "validation season, which would contaminate it — and is left as "
        "follow-up work alongside the Milestone 4 neural model, which must "
        "now beat logistic regression, not just LightGBM, to earn its place.",
        "",
        "## Models and hyperparameters",
        "",
        "- **M0 global:** Laplace-smoothed (α=1) outcome distribution, train only.",
        "- **M1 phase-only:** Laplace-smoothed distribution per phase "
        "(powerplay/middle/death), global fallback for unseen phases.",
        f"- **M2 logistic:** multinomial logistic regression, C={LOGISTIC_PARAMS['C']}, "
        f"max_iter={LOGISTIC_PARAMS['max_iter']}. Numeric features median-imputed "
        "(train medians) and standardised (train mean/std); categoricals one-hot "
        "with train categories seen ≥100 times, rarer/unseen mapped to `__other__`. "
        "Player IDs are not encoded: career/form rates already encode player "
        "level, and sparse player effects are deferred to Milestone 4 embeddings.",
        f"- **M3 LightGBM:** {LIGHTGBM_PARAMS['n_estimators']} rounds, "
        f"learning_rate={LIGHTGBM_PARAMS['learning_rate']}, "
        f"num_leaves={LIGHTGBM_PARAMS['num_leaves']}, "
        f"min_child_samples={LIGHTGBM_PARAMS['min_child_samples']}, "
        f"subsample={LIGHTGBM_PARAMS['subsample']}, "
        f"colsample_bytree={LIGHTGBM_PARAMS['colsample_bytree']}, "
        f"reg_lambda={LIGHTGBM_PARAMS['reg_lambda']}, seed {SEED}, deterministic "
        "row-wise histograms. Native categorical handling (integer codes fit on "
        "train, unseen = -1); missing values left as NaN for LightGBM to route.",
        "",
        "## Limitations",
        "",
        "- One validation season (74 matches) is a small, era-specific sample; "
        "the match-level bootstrap intervals above are the honest uncertainty. "
        "Rolling-origin evaluation by season is still to come.",
        "- The simplified 10-class target folds wides/no-balls/wickets/runs "
        "combinations into single classes; the conditional-head model "
        "(PLAN.md Section 5) should represent co-occurring events better.",
        "- Recent form is raw previous-window rates, not the context-adjusted "
        "residual form of PLAN.md Section 6; phase/pace-spin and handedness "
        "splits, remaining-resources, weather and tracking features are later "
        "ablations (Milestone 6).",
        "- `season_start_year` is a model feature, so 2025 is a mild "
        "extrapolation for both M2 and M3; era drift is only partially captured.",
        "",
    ]
    return "\n".join(lines)


def train_baselines_from_parquet(
    input_path: str | Path = "data/processed/features.parquet",
    output_dir: str | Path = "artifacts/milestone-3",
    report_path: str | Path = "reports/milestone-3-baselines.md",
) -> dict:
    """Train M0-M3 + ablations, write local artifacts and the report.

    The lazy scan filters to seasons up to 2025 before collecting, so 2026
    final-test rows are never loaded.
    """
    started = time.monotonic()
    df = (
        pl.scan_parquet(input_path)
        .filter((pl.col("season_start_year") <= VALIDATION_SEASON) & (~pl.col("is_super_over")))
        .collect()
    )
    train, validation = split_train_validation(df)
    outcome = train_all(train, validation)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "train_rows": train.height,
        "train_matches": train["match_id"].n_unique(),
        "validation_rows": validation.height,
        "validation_matches": validation["match_id"].n_unique(),
        "validation_season": VALIDATION_SEASON,
        "results": {
            name: {k: v for k, v in metrics.items() if k != "calibration_by_class"}
            for name, metrics in outcome["results"].items()
        },
        "ablations": outcome["ablations"],
        "runtime_seconds": time.monotonic() - started,
    }
    (output / "metrics.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    prediction_frame = validation.select(
        ["delivery_id", "match_id", "match_date", "label_outcome_class", "label_runs_total"]
    )
    for name, proba in outcome["predictions"].items():
        slug = name.split()[0].lower()
        for i, outcome_class in enumerate(OUTCOME_CLASSES):
            prediction_frame = prediction_frame.with_columns(
                pl.Series(f"{slug}_p_{outcome_class}", proba[:, i])
            )
    prediction_frame.write_parquet(output / "validation_predictions.parquet")

    with (output / "models.pkl").open("wb") as handle:
        pickle.dump(outcome["models"], handle)

    report = Path(report_path)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(render_report(train, validation, outcome))

    summary["report_path"] = str(report)
    summary["output_dir"] = str(output)
    return summary
