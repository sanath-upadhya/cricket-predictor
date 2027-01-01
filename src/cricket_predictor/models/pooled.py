"""Pooled neural model training/evaluation (Milestones 8, 12 and 13).

Predeclared protocol (written before any 2025 evaluation; see
reports/milestone-8-pooled-t20.md):

- Data: Cricsheet men's T20 only, 18 competitions (see competitions.py).
  2026 is the sealed final test across all competitions and is filtered out
  of the lazy scan, so it is never loaded.
- Calendar-year splits: inner train <2024, inner validation 2024 (early
  stopping + temperature), final train <2025, validation 2025 per
  competition and pooled. Super overs excluded.
- Variants: ``all`` (every men's T20 incl. associate T20Is) and
  ``restricted`` (leagues + T20Is where both teams are ICC full members).
  Both are evaluated on the identical full 2025 validation set.
- Architecture: Milestone 4 full model (embeddings + tabular MLP + GRU)
  plus a competition embedding. Team/competition identity enters through
  embeddings only, not tabular one-hots (hundreds of teams would blow up
  the tabular width); all other tabular features are unchanged.
- Compute-adjusted hyperparameters fixed a priori for ~9x the IPL data:
  batch 2048, max 8 inner epochs, patience 2; everything else as M4.
  3-seed temperature-scaled ensemble, seeds 42/43/44.
- Gates: (1) IPL non-inferiority — match-bootstrap 95% CI for
  (pooled - IPL-only M4) log loss on IPL 2025 entirely below +0.002;
  (2) pooled beats phase and logistic baselines on every major competition
  (>=25 validation matches). If no pooled variant passes gate 1, serving
  ships dual-bundle (IPL-only for IPL, pooled elsewhere).
- Shipping variant: the pooled variant with lower pooled 2025 log loss
  among those passing gate 1; if none passes, the lower pooled log loss
  variant ships for non-IPL competitions in the dual design. (Selection on
  validation is disclosed; 2026 remains the unbiased final test.)

Runs checkpoint per seed under the output directory and resume, because a
full run is hours on this VM.

Milestone 12 (men's ODI/List A) reuses the same machinery via
``train_odi`` with its own predeclared protocol, written before any ODI
2025 evaluation:

- Data: Cricsheet men's ODI + List A, 6 competition buckets (see
  competitions.ODI_COMPETITIONS). 2026 sealed, filtered in the scan.
- Splits identical: inner <2024 / inner-validation 2024 (early stopping
  + temperature), final train <2025, validation 2025. Super overs
  excluded. Rain-shortened/DLS matches kept (target overs known at chase
  start); no-result/tie matches contribute their deliveries.
- Variants: ``pooled`` (ODI + all List A) and ``odi_only`` (training rows
  from ODI internationals only). Both evaluated on the identical full
  2025 validation set. Same architecture (competition embedding),
  hyperparameters, seeds and ensemble as Milestone 8.
- Gates: (1) ODI non-inferiority -- match-bootstrap 95% CI for
  (pooled - odi_only) log loss on ODI 2025 entirely below +0.002;
  (2) pooled beats phase and logistic baselines on every major
  competition (>=25 validation matches). If gate 1 or 2 fails, serving
  ships dual within the format: odi_only model for ODI internationals,
  pooled model for List A competitions.
- The pooled variant's 2024 predictions (final ensemble, in-sample for
  2024) are persisted for particle-filter constant fitting, mirroring
  Milestone 10's disclosed caveat; the PF gate itself is 2025 held-out.

Milestone 13 (men's Test/first-class) reuses the same machinery via
``train_test`` with its own predeclared protocol, written before any
Test 2025 evaluation:

- Data: Cricsheet men's Tests (``test``) + men's multi-day/first-class
  (``fc``), canonical format TEST. 2026 sealed, filtered in the scan.
  Draws/declarations/follow-ons/rain-ruined matches all contribute
  deliveries; there are no super overs.
- Splits identical: inner <2024 / inner-validation 2024 (early stopping
  + temperature), final train <2025, validation 2025.
- Features: base pooled columns + ``TEST_EXTRA_COLUMNS`` (match lead,
  day/session proxies, ball-age cycle, follow-on state, fourth-innings
  target/required rate, draw pressure). Same architecture, seeds and
  ensemble; compute-adjusted config for ~5M rows (batch 4096, max 6
  inner epochs, patience 2; tabular/sequence arrays stored float16 in
  the trainer to fit VM memory -- input quantisation ~1e-3, documented
  in the milestone report).
- Variants: ``pooled`` (Test + first-class), ``test_only`` (training
  rows from Test internationals only) and ``pooled_weather`` (pooled +
  per-day morning weather features, Milestone 6 pipeline; see
  enrichment.weather TEST_WEATHER_FEATURE_COLUMNS). All evaluated on
  the identical full 2025 validation set.
- Gates: (1) Test non-inferiority -- match-bootstrap 95% CI for
  (pooled - test_only) log loss on Test 2025 entirely below +0.002;
  (2) pooled beats phase and logistic baselines on every major
  competition (>=25 validation matches: both buckets qualify);
  (3) weather -- match-bootstrap 95% CI for (pooled_weather - pooled)
  log loss on Test-international 2025 rows entirely below 0 and ECE no
  more than +0.002 worse; overall-rows diff and per-country breakdown
  are secondary/descriptive. Weather is enabled for serving only if
  gate 3 passes. If gate 1 or 2 fails, serving ships dual within the
  format: test_only model for Test internationals, pooled model for
  first-class.
- The pooled variant's 2024 predictions are persisted for
  particle-filter constant fitting, as Milestone 12.
"""

from __future__ import annotations

import gc
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from cricket_predictor.competitions import FULL_MEMBER_TEAMS, split_team_key
from cricket_predictor.enrichment.weather import (
    ODI_WEATHER_FEATURE_COLUMNS,
    TEST_WEATHER_FEATURE_COLUMNS,
)
from cricket_predictor.evaluation.metrics import (
    OUTCOME_CLASSES,
    bootstrap_log_loss_diff,
    encode_outcomes,
    summarise,
)
from cricket_predictor.features.build import TEST_EXTRA_COLUMNS
from cricket_predictor.logs import log_event
from cricket_predictor.models.neural import (
    DEFAULT_SEEDS,
    ENTITY_COLUMNS,
    NEURAL_CONFIG,
    _build_model,
    _class_prior_logits,
    _predict_logits,
    _require_torch,
    _train_one,
    apply_temperature,
    build_sequences,
    build_vocab,
    encode_ids_series,
    fit_temperature,
    softmax,
)
from cricket_predictor.models.train import (
    BASE_FEATURE_GROUPS,
    M14_FEATURE_GROUPS,
    MODEL_FEATURE_COLUMNS,
    SHIPPED_FEATURE_COLUMNS,
    OneHotFeatureEncoder,
    columns_for_groups,
    conditional_mean_runs,
)

logger = logging.getLogger("cricket_predictor.models")

VARIANTS: tuple[str, ...] = ("all", "restricted")
ODI_VARIANTS: tuple[str, ...] = ("pooled", "odi_only")
ODI_WEATHER_VARIANT = "pooled_weather"
ODI_NONINFERIORITY_MARGIN = 0.002
TEST_VARIANTS: tuple[str, ...] = ("pooled", "test_only", "pooled_weather")
TEST_NONINFERIORITY_MARGIN = 0.002
WEATHER_ECE_TOLERANCE = 0.002
MAJOR_COMPETITION_MIN_MATCHES = 25
IPL_NONINFERIORITY_MARGIN = 0.002
IPL_REFERENCE_LOG_LOSS = 1.5955

# Entity identity via embeddings only (see module docstring).
POOLED_FEATURE_COLUMNS: list[str] = [
    c for c in MODEL_FEATURE_COLUMNS if c not in ("batting_team", "bowling_team", "competition")
]
LOGISTIC_FEATURE_COLUMNS: list[str] = [
    c for c in MODEL_FEATURE_COLUMNS if c not in ("batting_team", "bowling_team")
]

POOLED_CONFIG = {
    **NEURAL_CONFIG,
    "batch_size": 2048,
    "max_epochs": 8,
    "patience": 2,
}

# Milestone 13 compute adjustment for ~5M eligible rows (predeclared).
TEST_CONFIG = {
    **NEURAL_CONFIG,
    "batch_size": 4096,
    "max_epochs": 6,
    "patience": 2,
}

_LOAD_COLUMNS = [
    "delivery_id",
    "match_id",
    "competition_id",
    "match_date",
    "innings_index",
    "delivery_index_in_innings",
    "striker_id",
    "bowler_id",
    "venue_id",
    "label_outcome_class",
    "label_runs_total",
    "label_wicket",
    "label_is_legal",
    *MODEL_FEATURE_COLUMNS,
]


def variant_mask(frame: pl.DataFrame, variant: str) -> np.ndarray:
    """Rows included in a variant's training data (validation is always all)."""

    if variant in ("all", "pooled", "pooled_weather"):
        return np.ones(frame.height, dtype=bool)
    if variant == "odi_only":
        return (frame["competition_id"] == "odi").to_numpy()
    if variant == "test_only":
        return (frame["competition_id"] == "test").to_numpy()
    if variant != "restricted":
        raise ValueError(f"Unknown variant {variant!r}")
    competition = frame["competition_id"].to_numpy()
    batting = np.array([split_team_key(v)[1] for v in frame["batting_team"].to_list()])
    bowling = np.array([split_team_key(v)[1] for v in frame["bowling_team"].to_list()])
    full = np.array(
        [
            b in FULL_MEMBER_TEAMS and w in FULL_MEMBER_TEAMS
            for b, w in zip(batting, bowling, strict=True)
        ]
    )
    return (competition != "t20i") | full


# Columns added to FEATURE_COLUMNS after the shipped T20 model trained
# (Milestone 12 format state). The shipped T20 encoder does not carry
# them, so the per-format "shipped" preset below excludes them for T20;
# without this, copied T20 seeds 42-44 would be encoder-incompatible
# with new ensemble seeds. ODI/Test shipped encoders match the shipped
# groups exactly (Test plus TEST_EXTRA_COLUMNS via extra_columns).
SHIPPED_FORMAT_EXCLUSIONS: dict[str, tuple[str, ...]] = {
    "t20": (
        "overs_per_innings",
        "innings_total_legal_balls",
        "legal_balls_remaining_fraction",
        "is_shortened_innings",
        "estimated_ball_age_overs",
        "bowler_balls_remaining_allowance",
        "wickets_balls_resource",
    ),
}

_ENTITY_TABULAR_EXCLUSIONS = ("batting_team", "bowling_team", "competition")


def shipped_feature_columns(format_name: str = "t20") -> list[str]:
    """Exact shipped tabular columns for a format (encoder order)."""
    excluded = set(_ENTITY_TABULAR_EXCLUSIONS) | set(SHIPPED_FORMAT_EXCLUSIONS.get(format_name, ()))
    return [c for c in SHIPPED_FEATURE_COLUMNS if c not in excluded]


def resolve_feature_columns(
    feature_groups: tuple[str, ...] | None, format_name: str = "t20"
) -> list[str] | None:
    """Tabular columns for an ablation feature-group selection.

    ``None`` keeps the default pooled columns (full current feature
    set). Otherwise groups are BASE_FEATURE_GROUPS / M14_FEATURE_GROUPS
    names, plus the ``shipped`` preset token: the exact shipped columns
    for the format (see SHIPPED_FORMAT_EXCLUSIONS), with any additional
    groups appended in model-column order. Milestone 14 family
    ablations are e.g. ``("shipped", "remaining_bat", "remaining_bowl")``
    vs the shipped reference predictions. Entity identity columns are
    never tabular (embeddings only).
    """
    if feature_groups is None:
        return None
    known = {*BASE_FEATURE_GROUPS, *M14_FEATURE_GROUPS, "shipped"}
    unknown = [g for g in feature_groups if g not in known]
    if unknown:
        raise ValueError(f"Unknown feature groups {unknown}; expected subset of {sorted(known)}")
    if not feature_groups:
        raise ValueError("feature_groups must be non-empty when given")
    columns: list[str] = []
    if "shipped" in feature_groups:
        columns.extend(shipped_feature_columns(format_name))
    rest = tuple(g for g in feature_groups if g != "shipped")
    if rest:
        for column in columns_for_groups(rest):
            if column not in _ENTITY_TABULAR_EXCLUSIONS and column not in columns:
                columns.append(column)
    if not columns:
        raise ValueError("feature_groups selected no columns")
    return columns


def _load_reference_predictions(
    path: str | Path, prefix: str, validation: pl.DataFrame
) -> np.ndarray:
    """Saved shipped 2025 probabilities aligned to validation rows.

    Joins on delivery_id (never positional: artifact dirs do not share
    row order) and fails loudly on any missing/duplicate row.
    """
    ref_path = Path(path)
    if not ref_path.is_file():
        raise ValueError(f"Reference predictions not found: {ref_path}")
    columns = [f"{prefix}_p_{outcome}" for outcome in OUTCOME_CLASSES]
    frame = pl.read_parquet(ref_path)
    missing = [c for c in ["delivery_id", *columns] if c not in frame.columns]
    if missing:
        raise ValueError(f"Reference predictions {ref_path} missing columns {missing}")
    if frame["delivery_id"].n_unique() != frame.height:
        raise ValueError(f"Reference predictions {ref_path} have duplicate delivery_id rows")
    joined = validation.select(pl.col("delivery_id").cast(pl.String)).join(
        frame.select([pl.col("delivery_id").cast(pl.String), *columns]),
        on="delivery_id",
        how="left",
    )
    if joined.height != validation.height or joined[columns[0]].null_count():
        raise ValueError(f"Reference predictions {ref_path} do not cover every 2025 validation row")
    return joined.select(columns).to_numpy().astype(np.float64)


def _gate_vs_reference(
    y: np.ndarray,
    proba: np.ndarray,
    reference: np.ndarray,
    runs: np.ndarray,
    mean_runs: np.ndarray,
    match_ids: np.ndarray,
) -> dict[str, Any]:
    """Milestone 14 gate: bootstrap CI below 0 and ECE worsening <= 0.002."""
    boot = bootstrap_log_loss_diff(y, proba, reference, match_ids)
    metrics = summarise(y, proba, runs, mean_runs)
    ref_metrics = summarise(y, reference, runs, mean_runs)
    return {
        **boot,
        "log_loss": metrics["log_loss"],
        "reference_log_loss": ref_metrics["log_loss"],
        "ece": metrics["binned_ece"],
        "reference_ece": ref_metrics["binned_ece"],
        "ece_tolerance": WEATHER_ECE_TOLERANCE,
        "passed": bool(
            boot["ci_95_high"] < 0
            and metrics["binned_ece"] <= ref_metrics["binned_ece"] + WEATHER_ECE_TOLERANCE
        ),
    }


def _encoder_to_json(encoder: OneHotFeatureEncoder) -> dict[str, Any]:
    return {
        "columns": encoder.columns,
        "numeric_columns": encoder.numeric_columns,
        "categorical_columns": encoder.categorical_columns,
        "medians": encoder.medians_,
        "means": encoder.means_,
        "stds": encoder.stds_,
        "categories": encoder.categories_,
        "feature_names": encoder.feature_names_,
    }


def _encode_labels(frame: pl.DataFrame) -> np.ndarray:
    """Outcome codes without materialising 5M label strings."""
    series = frame["label_outcome_class"]
    if series.dtype != pl.Categorical:
        return encode_outcomes(series.to_list())
    pairs = pl.DataFrame({"value": series, "code": series.to_physical()}).unique()
    physical = series.to_physical().to_numpy().astype(np.int64)
    lut = np.zeros(int(physical.max()) + 1 if len(physical) else 0, dtype=np.int64)
    for value, code in zip(pairs["value"].to_list(), pairs["code"].to_list(), strict=True):
        lut[code] = encode_outcomes([str(value)])[0]
    return lut[physical]


def _phase_baseline(
    frame: pl.DataFrame, train_mask: np.ndarray, validation_mask: np.ndarray
) -> np.ndarray:
    """Per-competition phase distribution from pre-2025 rows, pooled fallback."""

    y = _encode_labels(frame)
    phases = frame["phase"].to_list()
    competitions = frame["competition_id"].to_list()
    alpha = 1.0
    global_counts = np.bincount(y[train_mask], minlength=len(OUTCOME_CLASSES)) + alpha
    global_dist = global_counts / global_counts.sum()
    by_key: dict[tuple[str, str], np.ndarray] = {}
    grouped: dict[tuple[str, str], list[int]] = {}
    for i in np.flatnonzero(train_mask):
        grouped.setdefault((competitions[i], phases[i]), []).append(int(i))
    for key, rows in grouped.items():
        counts = np.bincount(y[rows], minlength=len(OUTCOME_CLASSES)) + alpha
        by_key[key] = counts / counts.sum()
    out = np.tile(global_dist, (int(validation_mask.sum()), 1))
    for j, i in enumerate(np.flatnonzero(validation_mask)):
        out[j] = by_key.get((competitions[i], phases[i]), global_dist)
    return out


def _logistic_baseline(
    frame: pl.DataFrame,
    train_mask: np.ndarray,
    validation_mask: np.ndarray,
    *,
    epochs: int = 3,
    chunk_rows: int = 200_000,
    columns: list[str] | None = None,
) -> np.ndarray:
    """Pooled multinomial logistic (SGD log-loss, chunked partial_fit).

    Context baseline only: fixed a priori (alpha 1e-5, constant eta0
    0.01, 3 epochs, averaged weights), competition one-hot included,
    team identity excluded. (The default SGD schedule diverges at this
    alpha; constant step is the standard stable choice.)
    """

    from sklearn.linear_model import SGDClassifier

    train = frame.filter(pl.Series(train_mask))
    encoder = OneHotFeatureEncoder(columns or LOGISTIC_FEATURE_COLUMNS).fit(train)
    y_all = _encode_labels(frame)
    train_idx = np.flatnonzero(train_mask)
    rng = np.random.default_rng(42)
    model = SGDClassifier(
        loss="log_loss",
        alpha=1e-5,
        learning_rate="constant",
        eta0=0.01,
        max_iter=1,
        tol=None,
        average=True,
        random_state=42,
        n_jobs=1,
    )
    classes = np.arange(len(OUTCOME_CLASSES))
    for _epoch in range(epochs):
        order = rng.permutation(train_idx)
        for start in range(0, len(order), chunk_rows):
            rows = order[start : start + chunk_rows]
            chunk = frame[rows.tolist()]
            model.partial_fit(encoder.transform(chunk), y_all[rows], classes=classes)
    validation = frame.filter(pl.Series(validation_mask))
    proba = np.empty((validation.height, len(OUTCOME_CLASSES)), dtype=np.float64)
    for start in range(0, validation.height, chunk_rows):
        chunk = validation.slice(start, chunk_rows)
        proba[start : start + chunk.height] = model.predict_proba(encoder.transform(chunk))
    # SGD classes_ is 0..9 by construction (classes passed to partial_fit).
    order = [list(model.classes_).index(i) for i in classes]
    return proba[:, order]


def _per_competition_metrics(
    frame: pl.DataFrame,
    validation_mask: np.ndarray,
    predictions: dict[str, np.ndarray],
    mean_runs: np.ndarray,
) -> dict[str, Any]:
    validation = frame.filter(pl.Series(validation_mask))
    y = encode_outcomes(validation["label_outcome_class"].to_list())
    runs = validation["label_runs_total"].to_numpy().astype(np.float64)
    competitions = validation["competition_id"].to_numpy()
    match_ids = validation["match_id"].to_numpy()
    out: dict[str, Any] = {}
    for competition_id in sorted(set(competitions.tolist())):
        rows = competitions == competition_id
        entry: dict[str, Any] = {
            "matches": int(len(set(match_ids[rows].tolist()))),
            "deliveries": int(rows.sum()),
            "models": {},
        }
        for name, proba in predictions.items():
            metrics = summarise(y[rows], proba[rows], runs[rows], mean_runs)
            entry["models"][name] = {
                k: metrics[k] for k in ("log_loss", "brier_wicket", "brier_boundary", "binned_ece")
            }
        out[competition_id] = entry
    return out


def _prepare_all(
    frame: pl.DataFrame,
    encoder: OneHotFeatureEncoder,
    vocabs: dict[str, dict],
    sequences: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Model arrays for every eligible row, shared across splits.

    The tabular matrix is stored float16 (standardised inputs; quantisation
    ~1e-3) and built in chunks: at multi-day scale (~5M rows) a float32
    matrix plus the feature frame would exceed VM memory. ``_batch``
    casts back to float32 per batch.
    """
    chunk_rows = 100_000
    if frame.height > 3_000_000:
        # Memory-map the tabular matrix: at multi-day scale it is
        # ~1.6 GB resident on top of the feature frame and sequences.
        import os

        os.makedirs("artifacts/.memmap", exist_ok=True)
        path = os.path.join("artifacts/.memmap", f"cricket_tabular_{os.getpid()}.npy")
        tabular = np.lib.format.open_memmap(
            path,
            mode="w+",
            dtype=np.float16,
            shape=(frame.height, len(encoder.feature_names_)),
        )
    else:
        tabular = np.empty((frame.height, len(encoder.feature_names_)), dtype=np.float16)
    for start in range(0, frame.height, chunk_rows):
        stop = min(start + chunk_rows, frame.height)
        tabular[start:stop] = encoder.transform(frame.slice(start, stop - start)).astype(np.float16)
    return {
        "tabular": tabular,
        "ids": {
            column: encode_ids_series(frame[column], vocabs[column]).astype(np.int32)
            for column, _ in ENTITY_COLUMNS
        },
        "seq_outcome": sequences["seq_outcome"],
        "seq_numeric": sequences["seq_numeric"],
        "seq_len": sequences["seq_len"],
        "y_all": _encode_labels(frame),
    }


def _view(prepared: dict[str, Any], mask: np.ndarray) -> dict[str, Any]:
    """Split view over shared prepared arrays (no per-split copies)."""

    rows = np.flatnonzero(mask)
    return {**prepared, "row_index": rows, "y": prepared["y_all"][rows]}


def _malloc_trim() -> None:
    """Return freed arenas to the OS (multi-GB transient allocations)."""
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def train_pooled(
    features_path: str | Path = "data/processed-t20/features.parquet",
    output_dir: str | Path = "artifacts/milestone-8",
    *,
    variants: tuple[str, ...] = VARIANTS,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    threads: int | None = 4,
    config: dict | None = None,
    ipl_reference_predictions: str | Path | None = (
        "artifacts/milestone-4/validation_predictions.parquet"
    ),
    baselines: bool = True,
    format_name: str = "t20",
    extra_columns: tuple[str, ...] = (),
    weather_columns: tuple[str, ...] = (),
    feature_groups: tuple[str, ...] | None = None,
    selected_epochs_override: int | dict[str, int] | None = None,
    reference_predictions: str | Path | None = None,
    reference_prefix: str | None = None,
) -> dict[str, Any]:
    """Train pooled variants; Milestone 14 options are keyword-only.

    ``feature_groups`` selects an ablation column subset (see
    ``resolve_feature_columns``; ``"shipped"`` = exact shipped columns).
    ``selected_epochs_override`` freezes the final-phase epoch count
    (int, or per-variant dict) instead of the inner median, so adding
    ensemble seeds 45/46 cannot invalidate resumed seeds 42-44 trained
    at the shipped count; inner runs still run for temperature fitting
    and their best epochs are recorded, not used for selection.
    ``reference_predictions`` + ``reference_prefix`` gate each variant
    against saved shipped 2025 probabilities (joined on delivery_id)
    instead of a retrained comparator variant, so single-variant
    ablation / weather / seed-expansion runs need no comparator.
    Inner-year (2024) predictions are persisted for every trained
    variant (particle-filter refit input), per variant and top-level
    for the primary variant.
    """
    torch = _require_torch()
    if threads is not None:
        torch.set_num_threads(threads)
    config = {**POOLED_CONFIG, **(config or {})}
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    load_weather = weather_columns if "pooled_weather" in variants else ()
    load_columns = list(dict.fromkeys([*_LOAD_COLUMNS, *extra_columns, *load_weather]))
    # Downcast in the scan itself: at multi-day scale (5.1M rows) the
    # plain collect plus a post-hoc cast copy OOMs the VM.
    lazy = pl.scan_parquet(features_path).filter(
        (pl.col("match_date") < pl.date(2026, 1, 1)) & (~pl.col("is_super_over"))
    )
    schema = lazy.collect_schema()
    expressions = []
    for name in load_columns:
        dtype = schema[name]
        if dtype in (pl.Float64, pl.Int64, pl.Int32) and name not in (
            "innings_index",
            "delivery_index_in_innings",
            "label_runs_total",
        ):
            # float16 feature storage: the standardised tabular matrix
            # is float16 anyway; this halves the resident frame.
            expressions.append(pl.col(name).cast(pl.Float16))
        elif dtype == pl.String:
            expressions.append(pl.col(name).cast(pl.Categorical))
        else:
            expressions.append(pl.col(name))
    frame = lazy.select(expressions).collect(engine="streaming")
    # Defensive: feature files built before the 7+ fold carry a "7+" label.
    frame = frame.with_columns(
        pl.when(pl.col("label_outcome_class") == "7+")
        .then(pl.lit("6"))
        .otherwise(pl.col("label_outcome_class"))
        .alias("label_outcome_class")
    )
    years = frame["match_date"].dt.year().to_numpy()
    validation_mask = years == 2025
    log_event(
        logger,
        logging.INFO,
        "job.progress",
        f"eligible rows {frame.height:,}; validation 2025 {int(validation_mask.sum()):,}",
    )
    sequences = build_sequences(frame)
    # float16 sequence storage at pooled scale (see _prepare_all);
    # build_sequences already memory-maps float16 at that scale, and
    # astype would copy it back into RAM.
    if sequences["seq_numeric"].dtype != np.float16:
        sequences["seq_numeric"] = sequences["seq_numeric"].astype(np.float16)
    _malloc_trim()
    y_val = encode_outcomes(
        frame.filter(pl.Series(validation_mask))["label_outcome_class"].to_list()
    )
    runs_val = (
        frame.filter(pl.Series(validation_mask))["label_runs_total"].to_numpy().astype(np.float64)
    )
    full_train_frame = frame.filter(pl.Series(years < 2025))
    mean_runs = conditional_mean_runs(
        full_train_frame,
        encode_outcomes(full_train_frame["label_outcome_class"].to_list()),
    )
    del full_train_frame

    results: dict[str, Any] = {
        "format": format_name,
        "config": {k: list(v) if isinstance(v, tuple) else v for k, v in config.items()},
        "seeds": list(seeds),
        "feature_groups": list(feature_groups) if feature_groups else None,
        "selected_epochs_override": selected_epochs_override,
        "reference_predictions": str(reference_predictions) if reference_predictions else None,
        "reference_prefix": reference_prefix,
        "eligible_rows": frame.height,
        "validation_rows": int(validation_mask.sum()),
        "variants": {},
    }
    predictions: dict[str, np.ndarray] = {}
    seed_subset_predictions: dict[str, np.ndarray] = {}

    base_columns = resolve_feature_columns(feature_groups, format_name)
    if base_columns is None:
        base_columns = list(POOLED_FEATURE_COLUMNS)
    for variant in variants:
        variant_started = time.monotonic()
        variant_columns = [
            *base_columns,
            *[c for c in extra_columns if c not in base_columns],
            *(
                [c for c in weather_columns if c not in base_columns]
                if variant == "pooled_weather"
                else []
            ),
        ]
        included = variant_mask(frame, variant)
        masks = {
            "inner_train": included & (years < 2024),
            "inner_validation": included & (years == 2024),
            "full_train": included & (years < 2025),
            "validation": validation_mask,
        }
        variant_dir = output / variant
        variant_dir.mkdir(parents=True, exist_ok=True)

        # Inner phase: early stopping + temperature.
        train_columns = [*variant_columns, *[c for c, _ in ENTITY_COLUMNS]]

        def _train_frame(
            mask: np.ndarray, columns: tuple[str, ...] = tuple(train_columns)
        ) -> pl.DataFrame:
            count = int(mask.sum())
            if count and mask[:count].all() and not mask[count:].any():
                return frame.slice(0, count).select(list(columns))
            return frame.filter(pl.Series(mask)).select(list(columns))

        inner_train_frame = _train_frame(masks["inner_train"])
        inner_encoder = OneHotFeatureEncoder(variant_columns).fit(inner_train_frame)
        inner_vocabs = {
            column: build_vocab(inner_train_frame[column].unique().to_list())
            for column, _ in ENTITY_COLUMNS
        }
        inner_vocab_sizes = {c: len(v) for c, v in inner_vocabs.items()}
        inner_tabular_dim = len(inner_encoder.feature_names_)
        del inner_train_frame
        gc.collect()
        inner_prepared = _prepare_all(frame, inner_encoder, inner_vocabs, sequences)
        inner_data = {
            name: _view(inner_prepared, masks[name]) for name in ("inner_train", "inner_validation")
        }
        inner_runs = []
        for seed in seeds:
            run_path = variant_dir / f"inner_seed{seed}.json"
            if run_path.is_file():
                resumed = json.loads(run_path.read_text())
                if resumed.get("seed") != seed:
                    raise ValueError(
                        f"{run_path} records seed {resumed.get('seed')}, expected {seed}; "
                        "refusing existence-keyed resume of a mismatched run"
                    )
                inner_runs.append(resumed)
                log_event(
                    logger,
                    logging.INFO,
                    "job.progress",
                    f"{variant} inner seed={seed} resumed",
                )
                continue
            run = _train_one(
                seed,
                "full",
                inner_data["inner_train"],
                inner_data["inner_validation"],
                inner_tabular_dim,
                inner_vocab_sizes,
                config,
                max_epochs=config["max_epochs"],
                patience=config["patience"],
                label=f"{variant} inner",
            )
            entry = {
                "seed": seed,
                "best_epoch": run["best_epoch"],
                "inner_log_loss": run["validation_log_loss"],
                "temperature": fit_temperature(
                    run["validation_logits"], inner_data["inner_validation"]["y"]
                ),
                "runtime_seconds": run["runtime_seconds"],
                "history": run["history"],
            }
            run_path.write_text(json.dumps(entry, indent=2) + "\n")
            inner_runs.append(entry)
            del run
            gc.collect()
        del inner_data, inner_prepared, inner_encoder, inner_vocabs
        gc.collect()
        _malloc_trim()
        median_epochs = int(np.median([r["best_epoch"] for r in inner_runs]))
        override = (
            selected_epochs_override.get(variant)
            if isinstance(selected_epochs_override, dict)
            else selected_epochs_override
        )
        if override is not None and int(override) < 1:
            raise ValueError(f"selected_epochs_override must be >= 1, got {override}")
        selected_epochs = int(override) if override is not None else median_epochs
        log_event(
            logger,
            logging.INFO,
            "job.progress",
            f"{variant}: inner best epochs {[r['best_epoch'] for r in inner_runs]}, "
            f"selected {selected_epochs}"
            + (f" (frozen override; inner median {median_epochs})" if override else ""),
            flush=True,
        )

        # Final phase: retrain on all pre-2025 variant rows.
        final_train_frame = _train_frame(masks["full_train"])
        final_encoder = OneHotFeatureEncoder(variant_columns).fit(final_train_frame)
        final_vocabs = {
            column: build_vocab(final_train_frame[column].unique().to_list())
            for column, _ in ENTITY_COLUMNS
        }
        final_vocab_sizes = {c: len(v) for c, v in final_vocabs.items()}
        tabular_dim = len(final_encoder.feature_names_)
        existing_encoder = variant_dir / "encoder.json"
        if existing_encoder.is_file():
            existing_columns = json.loads(existing_encoder.read_text()).get("columns")
            if existing_columns != variant_columns:
                raise ValueError(
                    f"{existing_encoder} columns do not match this run's variant "
                    "columns; resumed checkpoints would be encoder-incompatible. "
                    "Train into a fresh output directory or match the feature "
                    "selection (e.g. --feature-groups shipped,...)."
                )
        (variant_dir / "encoder.json").write_text(
            json.dumps(_encoder_to_json(final_encoder), indent=2, sort_keys=True) + "\n"
        )
        (variant_dir / "vocabs.json").write_text(json.dumps(final_vocabs, sort_keys=True) + "\n")
        del final_train_frame
        gc.collect()
        final_prepared = _prepare_all(frame, final_encoder, final_vocabs, sequences)
        final_data = {
            name: _view(final_prepared, masks[name]) for name in ("full_train", "validation")
        }
        final_runs = []
        validation_logits = []
        inner_year_logits = []
        inner_year_mask = years == 2024
        for inner_run, seed in zip(inner_runs, seeds, strict=True):
            run_path = variant_dir / f"final_seed{seed}.json"
            logits_path = variant_dir / f"validation_logits_seed{seed}.npy"
            checkpoint_path = variant_dir / f"full_seed{seed}.pt"
            inner_logits_path = variant_dir / f"inner_year_logits_seed{seed}.npy"
            if run_path.is_file() and logits_path.is_file() and checkpoint_path.is_file():
                resumed = json.loads(run_path.read_text())
                if resumed.get("seed") != seed:
                    raise ValueError(
                        f"{run_path} records seed {resumed.get('seed')}, expected {seed}"
                    )
                if abs(float(resumed["temperature"]) - float(inner_run["temperature"])) > 1e-9:
                    raise ValueError(
                        f"{run_path} temperature {resumed['temperature']} does not match "
                        f"inner seed {seed} temperature {inner_run['temperature']}; "
                        "refusing existence-keyed resume of a mismatched run"
                    )
                recorded_epochs = resumed.get("selected_epochs")
                if recorded_epochs is not None and int(recorded_epochs) != selected_epochs:
                    raise ValueError(
                        f"{run_path} was trained at {recorded_epochs} epochs, this run "
                        f"selected {selected_epochs}; freeze selected_epochs to the "
                        "resumed value or train into a fresh output directory"
                    )
                final_runs.append(resumed)
                validation_logits.append(np.load(logits_path))
                if inner_logits_path.is_file():
                    inner_year_logits.append(np.load(inner_logits_path))
                else:
                    # Backfill 2024 logits from the resumed checkpoint
                    # (e.g. copied shipped T20 seeds have none) so the
                    # particle-filter refit gets the exact ensemble.
                    model = _build_model(
                        tabular_dim,
                        final_vocab_sizes,
                        "full",
                        config,
                        _class_prior_logits(final_data["full_train"]["y"]),
                    )
                    model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
                    inner_logits = _predict_logits(model, _view(final_prepared, inner_year_mask))
                    np.save(inner_logits_path, inner_logits.astype(np.float32))
                    inner_year_logits.append(inner_logits)
                    del model
                    gc.collect()
                log_event(
                    logger,
                    logging.INFO,
                    "job.progress",
                    f"{variant} final seed={seed} resumed",
                )
                continue
            run = _train_one(
                seed,
                "full",
                final_data["full_train"],
                None,
                tabular_dim,
                final_vocab_sizes,
                config,
                max_epochs=selected_epochs,
                patience=config["patience"],
                label=f"{variant} final",
            )
            logits = _predict_logits(run["model"], final_data["validation"])
            torch.save(run["model"].state_dict(), checkpoint_path)
            np.save(logits_path, logits.astype(np.float32))
            # Inner-year (2024) logits for every trained variant: the
            # particle-filter refit needs the exact shipping ensemble
            # (ODI pooled_weather included), not only "pooled".
            inner_logits = _predict_logits(run["model"], _view(final_prepared, inner_year_mask))
            np.save(inner_logits_path, inner_logits.astype(np.float32))
            inner_year_logits.append(inner_logits)
            entry = {
                "seed": seed,
                "selected_epochs": selected_epochs,
                "temperature": inner_run["temperature"],
                "runtime_seconds": run["runtime_seconds"],
                "validation_log_loss_raw": summarise(y_val, softmax(logits), runs_val, mean_runs)[
                    "log_loss"
                ],
            }
            run_path.write_text(json.dumps(entry, indent=2) + "\n")
            final_runs.append(entry)
            validation_logits.append(logits)
            del run
            gc.collect()
        del final_data, final_prepared
        gc.collect()
        _malloc_trim()

        raw_ensemble = np.mean([softmax(logits) for logits in validation_logits], axis=0)
        scaled_ensemble = np.mean(
            [
                apply_temperature(logits, run["temperature"])
                for logits, run in zip(validation_logits, final_runs, strict=True)
            ],
            axis=0,
        )
        predictions[f"pooled_{variant}"] = scaled_ensemble
        if len(seeds) > 3:
            # 5-vs-3 seed gate input: first-three-seed subset ensemble
            # (seeds are passed shipped-first, e.g. 42,43,44,45,46).
            seed_subset_predictions[f"pooled_{variant}_first3"] = np.mean(
                [
                    apply_temperature(logits, run["temperature"])
                    for logits, run in zip(validation_logits[:3], final_runs[:3], strict=True)
                ],
                axis=0,
            )
        if len(inner_year_logits) == len(seeds):
            inner_scaled = np.mean(
                [
                    apply_temperature(logits, run["temperature"])
                    for logits, run in zip(inner_year_logits, final_runs, strict=True)
                ],
                axis=0,
            )
            inner_frame = frame.filter(pl.Series(inner_year_mask)).select(
                [
                    "delivery_id",
                    "match_id",
                    "competition_id",
                    "match_date",
                    "innings_index",
                    "label_outcome_class",
                ]
            )
            for i, outcome in enumerate(OUTCOME_CLASSES):
                inner_frame = inner_frame.with_columns(
                    pl.Series(f"pooled_{variant}_p_{outcome}", inner_scaled[:, i])
                )
            inner_frame.write_parquet(variant_dir / "inner_year_predictions.parquet")
            primary_variant = (
                "pooled_weather"
                if "pooled_weather" in variants
                else "pooled"
                if "pooled" in variants
                else variants[0]
            )
            if variant == primary_variant:
                inner_frame.write_parquet(output / "inner_year_predictions.parquet")
            log_event(
                logger,
                logging.INFO,
                "job.progress",
                f"persisted 2024 predictions ({variant}) {inner_frame.height:,} rows",
            )
        variant_metrics = summarise(y_val, scaled_ensemble, runs_val, mean_runs)
        results["variants"][variant] = {
            "train_rows": int(masks["full_train"].sum()),
            "inner_train_rows": int(masks["inner_train"].sum()),
            "inner_validation_rows": int(masks["inner_validation"].sum()),
            "selected_epochs": selected_epochs,
            "selected_epochs_frozen": override is not None,
            "feature_columns": variant_columns,
            "inner_runs": [{k: v for k, v in r.items() if k != "history"} for r in inner_runs],
            "final_runs": final_runs,
            "tabular_dim": tabular_dim,
            "vocab_sizes": final_vocab_sizes,
            "metrics": {k: v for k, v in variant_metrics.items() if k != "calibration_by_class"},
            "metrics_raw_log_loss": summarise(y_val, raw_ensemble, runs_val, mean_runs)["log_loss"],
            "calibration_by_class": variant_metrics["calibration_by_class"],
            "runtime_seconds": time.monotonic() - variant_started,
        }
        log_event(
            logger,
            logging.INFO,
            "job.progress",
            f"{variant}: pooled 2025 log loss {variant_metrics['log_loss']:.4f}",
        )

    if baselines:
        predictions["phase"] = _phase_baseline(frame, years < 2025, validation_mask)
        log_event(logger, logging.INFO, "job.progress", "phase baseline done")
        predictions["logistic"] = _logistic_baseline(
            frame,
            years < 2025,
            validation_mask,
            columns=[
                *(
                    [c for c in base_columns if c not in ("batting_team", "bowling_team")]
                    + (["competition"] if "competition" not in base_columns else [])
                    if feature_groups is not None
                    else LOGISTIC_FEATURE_COLUMNS
                ),
                *[c for c in extra_columns if c not in base_columns],
            ],
        )
        log_event(logger, logging.INFO, "job.progress", "logistic baseline done")
        results["baselines"] = {
            name: {
                k: v
                for k, v in summarise(y_val, predictions[name], runs_val, mean_runs).items()
                if k != "calibration_by_class"
            }
            for name in ("phase", "logistic")
        }

    results["per_competition"] = _per_competition_metrics(
        frame, validation_mask, predictions, mean_runs
    )

    validation = frame.filter(pl.Series(validation_mask))
    if format_name == "odi":
        # ODI non-inferiority gate: pooled vs ODI-only on ODI 2025 rows.
        # Single-variant Milestone 14 runs (weather/ablation) skip it and
        # gate against saved reference predictions instead.
        odi_rows = (validation["competition_id"] == "odi").to_numpy()
        if "pooled_pooled" in predictions and "pooled_odi_only" in predictions:
            boot = bootstrap_log_loss_diff(
                y_val[odi_rows],
                predictions["pooled_pooled"][odi_rows],
                predictions["pooled_odi_only"][odi_rows],
                validation["match_id"].to_numpy()[odi_rows],
            )
            results["odi_gate"] = {
                **boot,
                "margin": ODI_NONINFERIORITY_MARGIN,
                "passed": bool(boot["ci_95_high"] < ODI_NONINFERIORITY_MARGIN),
                "odi_log_loss_pooled": summarise(
                    y_val[odi_rows],
                    predictions["pooled_pooled"][odi_rows],
                    runs_val[odi_rows],
                    mean_runs,
                )["log_loss"],
                "odi_log_loss_odi_only": summarise(
                    y_val[odi_rows],
                    predictions["pooled_odi_only"][odi_rows],
                    runs_val[odi_rows],
                    mean_runs,
                )["log_loss"],
            }
        results["list_a_log_loss"] = {
            variant: summarise(
                y_val[~odi_rows],
                predictions[f"pooled_{variant}"][~odi_rows],
                runs_val[~odi_rows],
                mean_runs,
            )["log_loss"]
            for variant in variants
        }
    if format_name == "test":
        # Test non-inferiority gate: pooled vs Test-only on Test 2025
        # rows. Single-variant Milestone 14 runs skip it (reference gate).
        test_rows = (validation["competition_id"] == "test").to_numpy()
        if "pooled_pooled" in predictions and "pooled_test_only" in predictions:
            boot = bootstrap_log_loss_diff(
                y_val[test_rows],
                predictions["pooled_pooled"][test_rows],
                predictions["pooled_test_only"][test_rows],
                validation["match_id"].to_numpy()[test_rows],
            )
            results["test_gate"] = {
                **boot,
                "margin": TEST_NONINFERIORITY_MARGIN,
                "passed": bool(boot["ci_95_high"] < TEST_NONINFERIORITY_MARGIN),
                "test_log_loss_pooled": summarise(
                    y_val[test_rows],
                    predictions["pooled_pooled"][test_rows],
                    runs_val[test_rows],
                    mean_runs,
                )["log_loss"],
                "test_log_loss_test_only": summarise(
                    y_val[test_rows],
                    predictions["pooled_test_only"][test_rows],
                    runs_val[test_rows],
                    mean_runs,
                )["log_loss"],
            }
        results["fc_log_loss"] = {
            variant: summarise(
                y_val[~test_rows],
                predictions[f"pooled_{variant}"][~test_rows],
                runs_val[~test_rows],
                mean_runs,
            )["log_loss"]
            for variant in variants
        }
        if "pooled_pooled_weather" in predictions and "pooled_pooled" in predictions:
            # Weather gate (predeclared): primary rows are Test
            # internationals 2025; overall diff is secondary.
            weather_boot = bootstrap_log_loss_diff(
                y_val[test_rows],
                predictions["pooled_pooled_weather"][test_rows],
                predictions["pooled_pooled"][test_rows],
                validation["match_id"].to_numpy()[test_rows],
            )
            overall_boot = bootstrap_log_loss_diff(
                y_val,
                predictions["pooled_pooled_weather"],
                predictions["pooled_pooled"],
                validation["match_id"].to_numpy(),
            )
            ece_pooled = summarise(
                y_val[test_rows],
                predictions["pooled_pooled"][test_rows],
                runs_val[test_rows],
                mean_runs,
            )["binned_ece"]
            ece_weather = summarise(
                y_val[test_rows],
                predictions["pooled_pooled_weather"][test_rows],
                runs_val[test_rows],
                mean_runs,
            )["binned_ece"]
            results["weather_gate"] = {
                **weather_boot,
                "overall": overall_boot,
                "ece_pooled_test_rows": ece_pooled,
                "ece_weather_test_rows": ece_weather,
                "ece_tolerance": WEATHER_ECE_TOLERANCE,
                "passed": bool(
                    weather_boot["ci_95_high"] < 0
                    and ece_weather <= ece_pooled + WEATHER_ECE_TOLERANCE
                ),
            }
    # Milestone 14 reference-prediction gate: each variant (and its
    # first-three-seed subset) vs saved shipped 2025 probabilities on
    # identical rows. No comparator variant training required. Primary
    # subset rows are ODI/Test internationals for those formats.
    if reference_predictions is not None:
        if not reference_prefix:
            raise ValueError("reference_prefix is required with reference_predictions")
        reference_proba = _load_reference_predictions(
            reference_predictions, reference_prefix, validation
        )
        primary_competition = {"odi": "odi", "test": "test"}.get(format_name)
        primary_rows = (
            (validation["competition_id"] == primary_competition).to_numpy()
            if primary_competition
            else None
        )
        match_ids = validation["match_id"].to_numpy()
        competitions = validation["competition_id"].to_numpy()
        results["reference_gate"] = {}
        gate_inputs = {f"pooled_{v}": predictions[f"pooled_{v}"] for v in variants}
        gate_inputs.update(seed_subset_predictions)
        for name, proba in gate_inputs.items():
            entry = _gate_vs_reference(
                y_val, proba, reference_proba, runs_val, mean_runs, match_ids
            )
            if primary_rows is not None and primary_rows.any():
                entry["primary"] = {
                    "competition_id": primary_competition,
                    **_gate_vs_reference(
                        y_val[primary_rows],
                        proba[primary_rows],
                        reference_proba[primary_rows],
                        runs_val[primary_rows],
                        mean_runs,
                        match_ids[primary_rows],
                    ),
                }
            entry["per_competition"] = {}
            for competition_id in sorted(set(competitions.tolist())):
                rows = competitions == competition_id
                entry["per_competition"][competition_id] = {
                    "matches": int(len(set(match_ids[rows].tolist()))),
                    "log_loss": summarise(y_val[rows], proba[rows], runs_val[rows], mean_runs)[
                        "log_loss"
                    ],
                    "reference_log_loss": summarise(
                        y_val[rows], reference_proba[rows], runs_val[rows], mean_runs
                    )["log_loss"],
                }
            results["reference_gate"][name] = entry
            print(
                f"reference gate {name}: log loss {entry['log_loss']:.4f} vs "
                f"{entry['reference_log_loss']:.4f}, passed={entry['passed']}",
                flush=True,
            )
    if seed_subset_predictions:
        # 5-vs-3 seed gate within this run (full ensemble vs first
        # three seeds), same CI/ECE rule; factorial with weather for
        # ODI (weather effect is the first3-vs-reference entry above).
        match_ids = validation["match_id"].to_numpy()
        results["seed_subset_gate"] = {}
        for name, subset_proba in seed_subset_predictions.items():
            variant = name.removeprefix("pooled_").removesuffix("_first3")
            results["seed_subset_gate"][variant] = {
                "subset_seeds": list(seeds[:3]),
                "full_seeds": list(seeds),
                **_gate_vs_reference(
                    y_val,
                    predictions[f"pooled_{variant}"],
                    subset_proba,
                    runs_val,
                    mean_runs,
                    match_ids,
                ),
            }
            subset_metrics = summarise(y_val, subset_proba, runs_val, mean_runs)
            results["variants"][variant]["first3_metrics"] = {
                k: subset_metrics[k]
                for k in ("log_loss", "brier_wicket", "brier_boundary", "binned_ece")
            }
    # Baseline gate per major competition.
    results["baseline_gate"] = {}
    for variant in variants:
        failures = []
        for competition_id, entry in results["per_competition"].items():
            if entry["matches"] < MAJOR_COMPETITION_MIN_MATCHES:
                continue
            pooled_ll = entry["models"][f"pooled_{variant}"]["log_loss"]
            for baseline in ("phase", "logistic"):
                if (
                    baseline in entry["models"]
                    and pooled_ll >= entry["models"][baseline]["log_loss"]
                ):
                    failures.append(
                        {
                            "competition_id": competition_id,
                            "baseline": baseline,
                            "pooled_log_loss": pooled_ll,
                            "baseline_log_loss": entry["models"][baseline]["log_loss"],
                        }
                    )
        results["baseline_gate"][variant] = {
            "major_min_matches": MAJOR_COMPETITION_MIN_MATCHES,
            "passed": not failures,
            "failures": failures,
        }

    if format_name == "test":
        baseline_passed = results["baseline_gate"].get("pooled", {}).get("passed", True)
        if "test_gate" in results:
            single = bool(results["test_gate"]["passed"] and baseline_passed)
            weather_passed = bool(results.get("weather_gate", {}).get("passed"))
            results["shipping"] = {
                "variant": "pooled_weather" if weather_passed else "pooled",
                "dual_bundle": not single,
                "weather_enabled": weather_passed,
                "rule": (
                    "single pooled Test/first-class model"
                    + (" with weather features (weather gate passed)" if weather_passed else "")
                    + ": Test non-inferiority and baseline gates passed"
                    if single
                    else "dual within format: test_only model for Test "
                    "internationals, pooled model for first-class "
                    "(gate failure reported, not hidden)"
                    + (
                        "; weather gate passed for the pooled route"
                        if weather_passed
                        else "; weather stays off (gate not passed)"
                    )
                ),
            }
        else:
            # Milestone 14 single-variant run: shipping is the trained
            # variant; the reference gate verdict is recorded, not hidden.
            variant = "pooled_weather" if "pooled_weather" in variants else variants[0]
            gate = results.get("reference_gate", {}).get(f"pooled_{variant}", {})
            results["shipping"] = {
                "variant": variant,
                "dual_bundle": False,
                "weather_enabled": bool(variant == "pooled_weather" and gate.get("passed")),
                "rule": (
                    "Milestone 14 single-variant run; reference gate "
                    + ("passed" if gate.get("passed") else "not passed/unmeasured")
                    + " vs saved shipped predictions (see reference_gate)"
                ),
            }
    elif format_name == "odi":
        if "odi_gate" in results and "pooled_weather" not in variants:
            baseline_passed = results["baseline_gate"].get("pooled", {}).get("passed", True)
            single = bool(results["odi_gate"]["passed"] and baseline_passed)
            results["shipping"] = {
                "variant": "pooled",
                "dual_bundle": not single,
                "weather_enabled": False,
                "rule": (
                    "single pooled ODI/List A model: ODI non-inferiority and baseline gates passed"
                    if single
                    else "dual within format: odi_only model for ODI "
                    "internationals, pooled model for List A competitions "
                    "(gate failure reported, not hidden)"
                ),
            }
        else:
            # Milestone 14: ODI weather (gate predeclared/passed in the
            # ablation; repo-trained ensemble re-gated vs the saved
            # Milestone 12 reference) or a single-variant ablation.
            variant = "pooled_weather" if "pooled_weather" in variants else variants[0]
            gate = results.get("reference_gate", {}).get(f"pooled_{variant}", {})
            first3_gate = results.get("reference_gate", {}).get(f"pooled_{variant}_first3", {})
            weather_gate_passed = bool(
                variant == "pooled_weather"
                and (first3_gate.get("passed") if first3_gate else gate.get("passed"))
            )
            results["shipping"] = {
                "variant": variant,
                "dual_bundle": False,
                "weather_enabled": weather_gate_passed,
                "rule": (
                    "single pooled ODI/List A model"
                    + (
                        " with morning weather features (Milestone 14; "
                        "re-gate vs Milestone 12 reference "
                        + ("passed" if weather_gate_passed else "FAILED - do not ship weather")
                        + ")"
                        if variant == "pooled_weather"
                        else "; Milestone 14 single-variant run, reference gate "
                        + ("passed" if gate.get("passed") else "not passed/unmeasured")
                    )
                ),
            }
    elif reference_predictions is not None or len(variants) == 1:
        # Milestone 14 single-variant / reference-gated T20 run: no IPL
        # comparator retraining; verdict lives in reference_gate.
        variant = variants[0]
        gate = results.get("reference_gate", {}).get(f"pooled_{variant}", {})
        results["shipping"] = {
            "variant": variant,
            "dual_bundle": False,
            "rule": (
                "Milestone 14 single-variant run; reference gate "
                + ("passed" if gate.get("passed") else "not passed/unmeasured")
                + " vs saved shipped predictions (see reference_gate)"
            ),
        }
    else:
        ipl_rows = (validation["competition_id"] == "ipl").to_numpy()
        results["ipl_gate"] = {}
        reference = None
        if ipl_reference_predictions is not None:
            ref_path = Path(ipl_reference_predictions)
            if ref_path.is_file():
                ref_frame = pl.read_parquet(ref_path)
                columns = [f"m4_full_p_{outcome}" for outcome in OUTCOME_CLASSES]
                ipl_validation = validation.filter(pl.col("competition_id") == "ipl")
                joined = ipl_validation.select("delivery_id").join(
                    ref_frame.select(["delivery_id", *columns]), on="delivery_id", how="left"
                )
                if (
                    joined.height == ipl_validation.height
                    and joined[columns[0]].null_count() == 0
                    and ref_frame["delivery_id"].n_unique() == ref_frame.height
                ):
                    reference = joined.select(columns).to_numpy().astype(np.float64)
        if reference is not None:
            ref_ipl = reference
            ref_log_loss = summarise(y_val[ipl_rows], ref_ipl, runs_val[ipl_rows], mean_runs)[
                "log_loss"
            ]
            results["ipl_reference_log_loss"] = ref_log_loss
            for variant in variants:
                proba = predictions[f"pooled_{variant}"][ipl_rows]
                boot = bootstrap_log_loss_diff(
                    y_val[ipl_rows],
                    proba,
                    ref_ipl,
                    validation["match_id"].to_numpy()[ipl_rows],
                )
                results["ipl_gate"][variant] = {
                    **boot,
                    "margin": IPL_NONINFERIORITY_MARGIN,
                    "passed": bool(boot["ci_95_high"] < IPL_NONINFERIORITY_MARGIN),
                }

        # Non-IPL log loss: the dual design's pooled model serves non-IPL only,
        # so variant selection there uses non-IPL validation rows.
        non_ipl_rows = ~ipl_rows
        results["non_ipl_log_loss"] = {
            variant: summarise(
                y_val[non_ipl_rows],
                predictions[f"pooled_{variant}"][non_ipl_rows],
                runs_val[non_ipl_rows],
                mean_runs,
            )["log_loss"]
            for variant in variants
        }
        if reference is None:
            log_event(
                logger,
                logging.WARNING,
                "train.reference_missing",
                "IPL reference predictions missing/incomplete; "
                "IPL gate unmeasured, shipping defaults to dual bundle",
            )

        # Shipping decision per predeclared rule: a single pooled model ships
        # only if it passes both the IPL non-inferiority gate and the baseline
        # gate; otherwise the dual design ships (IPL-only for IPL).
        baseline_passing = [
            v for v in variants if results["baseline_gate"].get(v, {}).get("passed", True)
        ]
        passing = [v for v in baseline_passing if results["ipl_gate"].get(v, {}).get("passed")]
        if passing:
            shipping = min(passing, key=lambda v: results["variants"][v]["metrics"]["log_loss"])
            rule = "lower pooled 2025 log loss among variants passing both gates"
        else:
            pool = baseline_passing or list(variants)
            shipping = min(pool, key=lambda v: results["non_ipl_log_loss"][v])
            rule = (
                "no variant passed both gates: dual bundle (IPL-only for IPL), "
                "lower non-IPL 2025 log loss among baseline-gate passers"
                if baseline_passing
                else "no variant passed the baseline gate: dual bundle, lower "
                "non-IPL 2025 log loss (baseline gate failure reported, not hidden)"
            )
            if reference is None:
                rule += "; IPL gate unmeasured (reference predictions missing)"
        results["shipping"] = {
            "variant": shipping,
            "dual_bundle": not passing,
            "rule": rule,
        }
    results["runtime_seconds"] = time.monotonic() - started
    results["torch_version"] = torch.__version__

    # Persist predictions + metrics (artifacts only, never committed).
    prediction_frame = validation.select(
        ["delivery_id", "match_id", "competition_id", "match_date", "label_outcome_class"]
    )
    for name, proba in predictions.items():
        for i, outcome in enumerate(OUTCOME_CLASSES):
            prediction_frame = prediction_frame.with_columns(
                pl.Series(f"{name}_p_{outcome}", proba[:, i])
            )
    prediction_frame.write_parquet(output / "validation_predictions.parquet")
    (output / "metrics.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    return results


def train_odi(
    features_path: str | Path = "data/processed-odi/features.parquet",
    output_dir: str | Path = "artifacts/milestone-12",
    *,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    threads: int | None = 4,
    config: dict | None = None,
    weather_features_path: str | Path | None = None,
    variants: tuple[str, ...] | None = None,
    baselines: bool = True,
    feature_groups: tuple[str, ...] | None = None,
    selected_epochs_override: int | dict[str, int] | None = None,
    reference_predictions: str | Path | None = None,
    reference_prefix: str | None = None,
) -> dict[str, Any]:
    """Train men's ODI/List A models (Milestone 12 + 14 weather).

    Default is the Milestone 12 pooled vs ODI-only pair. When
    ``weather_features_path`` is given (features parquet carrying the
    ODI weather columns, from ``build-odi-weather-features``) the
    default variant is ``pooled_weather`` only, mirroring ``train_test``;
    pass ``variants`` explicitly for any other combination. Milestone 14
    options (feature-group subsets, frozen epochs, reference gate) pass
    through to ``train_pooled``.
    """

    path = weather_features_path or features_path
    chosen = variants or ((ODI_WEATHER_VARIANT,) if weather_features_path else ODI_VARIANTS)
    return train_pooled(
        path,
        output_dir,
        variants=chosen,
        seeds=seeds,
        threads=threads,
        config=config,
        ipl_reference_predictions=None,
        baselines=baselines,
        format_name="odi",
        weather_columns=tuple(ODI_WEATHER_FEATURE_COLUMNS),
        feature_groups=feature_groups,
        selected_epochs_override=selected_epochs_override,
        reference_predictions=reference_predictions,
        reference_prefix=reference_prefix,
    )


def train_test(
    features_path: str | Path = "data/processed-test/features.parquet",
    output_dir: str | Path = "artifacts/milestone-13",
    *,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    threads: int | None = 4,
    config: dict | None = None,
    weather_features_path: str | Path | None = None,
    variants: tuple[str, ...] | None = None,
    baselines: bool = True,
    feature_groups: tuple[str, ...] | None = None,
    selected_epochs_override: int | dict[str, int] | None = None,
    reference_predictions: str | Path | None = None,
    reference_prefix: str | None = None,
) -> dict[str, Any]:
    """Train men's Test/first-class models (Milestone 13).

    When ``weather_features_path`` is given it must be a features parquet
    carrying the base + TEST_EXTRA + weather columns; all variants train
    from it (non-weather variants simply do not select the weather
    columns) so every variant sees identical rows. Milestone 14 options
    pass through to ``train_pooled``.
    """

    path = weather_features_path or features_path
    chosen = variants or (TEST_VARIANTS if weather_features_path else ("pooled", "test_only"))
    return train_pooled(
        path,
        output_dir,
        variants=chosen,
        seeds=seeds,
        threads=threads,
        config={**TEST_CONFIG, **(config or {})},
        ipl_reference_predictions=None,
        baselines=baselines,
        format_name="test",
        extra_columns=tuple(TEST_EXTRA_COLUMNS),
        weather_columns=tuple(TEST_WEATHER_FEATURE_COLUMNS),
        feature_groups=feature_groups,
        selected_epochs_override=selected_epochs_override,
        reference_predictions=reference_predictions,
        reference_prefix=reference_prefix,
    )
