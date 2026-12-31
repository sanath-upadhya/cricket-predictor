"""Milestone 4: PyTorch neural model with embeddings, tabular MLP and GRU.

Design (PLAN.md Sections 5 and 7, updated by Milestone 3 evidence):

- Embeddings for batter (striker), bowler, venue, batting team and bowling
  team, with an unknown index for unseen entities and embedding dropout to
  the unknown index during training, so rare/unseen players shrink toward
  the average embedding.
- Tabular MLP over the Milestone 2 feature columns, using the same
  train-only one-hot/scaling preprocessing as the M2 logistic regression.
- Small GRU over the previous 12 deliveries of the same innings. Sequence
  inputs come strictly from earlier deliveries; the current delivery's
  label is never in its own sequence (tested).
- Single 10-class outcome head, identical classes to Milestone 3 for
  comparability. The conditional heads of PLAN.md Section 5 are deferred.

Gate: Milestone 3 showed logistic regression (2025 log loss 1.6060) is the
strongest model, ahead of LightGBM (1.6315). The neural model therefore
ships only if it beats logistic regression on log loss with calibration at
least comparable. Otherwise the negative result is documented and logistic
remains the production candidate.

Protocol (no 2025 contamination):

- Inner split: train on seasons before 2024, inner-validate on 2024 for
  early stopping / epoch selection and temperature scaling.
- Final models retrain on all pre-2025 data for the median selected epoch
  count, then evaluate on the 2025 validation season once per predeclared
  variant. The 2026 season is never loaded (lazy-scan filter), exactly as
  in Milestone 3.
- Predeclared primary model: full embeddings + MLP + GRU, 3-seed ensemble,
  temperature-scaled with temperatures fitted on inner validation. Raw
  (unscaled) ensemble probabilities are also reported. The no-GRU variant
  is a descriptive ablation.
- Hyperparameters are fixed a priori. No class weighting and no label
  smoothing: both distort calibration and log loss.

PyTorch is an optional dependency (the ``neural`` extra) so the base
package and CI stay light: the PyPI Linux wheel pulls multi-GB CUDA
dependencies. This module imports torch lazily and fails with install
instructions if it is absent. Sequence construction, splits, vocabularies
and temperature scaling are pure NumPy and testable without torch.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from cricket_predictor.evaluation.metrics import (
    OUTCOME_CLASSES,
    bootstrap_log_loss_diff,
    encode_outcomes,
    summarise,
)
from cricket_predictor.logs import log_event
from cricket_predictor.models.train import (
    MODEL_FEATURE_COLUMNS,
    OneHotFeatureEncoder,
    conditional_mean_runs,
    split_train_validation,
)

logger = logging.getLogger("cricket_predictor.models")

INNER_TRAIN_MAX_SEASON = 2023
INNER_VALIDATION_SEASON = 2024
VALIDATION_SEASON = 2025
SEQUENCE_LENGTH = 12
PAD_OUTCOME_INDEX = len(OUTCOME_CLASSES)  # 10; embedding padding index
PHASES: tuple[str, ...] = ("powerplay", "middle", "death")

# Entity columns embedded by the model: (frame column, embedding dim).
ENTITY_COLUMNS: tuple[tuple[str, int], ...] = (
    ("striker_id", 16),
    ("bowler_id", 16),
    ("venue_id", 8),
    ("batting_team", 8),
    ("bowling_team", 8),
    ("competition", 8),
)
UNKNOWN_INDEX = 0

# Fixed a priori; nothing here was tuned on the 2025 validation season.
NEURAL_CONFIG = {
    "hidden_dims": (256, 128),
    "gru_hidden": 32,
    "outcome_embedding_dim": 8,
    "dropout": 0.15,
    "embedding_dropout": 0.10,
    "learning_rate": 1e-3,
    "weight_decay": 1e-2,
    "batch_size": 1024,
    "max_epochs": 30,
    "patience": 5,
}
DEFAULT_SEEDS: tuple[int, ...] = (42, 43, 44)
VARIANTS: tuple[str, ...] = ("full", "no_gru")
PRIMARY_VARIANT = "full"

# Milestone 3 reference numbers on the identical 2025 validation rows,
# reproduced from artifacts/milestone-3 predictions when available.
MILESTONE3_LOG_LOSS = {"M1 phase-only": 1.6431, "M2 logistic": 1.6060, "M3 LightGBM": 1.6315}

_TORCH_INSTALL_HINT = (
    "PyTorch is required for the neural model but is not installed. "
    'On macOS: pip install -e ".[neural]". '
    "On Linux (CPU-only, avoids multi-GB CUDA wheels): "
    "pip install torch --index-url https://download.pytorch.org/whl/cpu "
    'then pip install -e ".[neural]" --no-deps'
)


def _require_torch():
    try:
        import torch
    except ImportError as error:
        raise RuntimeError(_TORCH_INSTALL_HINT) from error
    return torch


# ---------------------------------------------------------------------------
# Chronological splits. The 2026 final test season is sealed exactly as in
# Milestone 3: dropped here and filtered out of the lazy scan in the CLI.
# ---------------------------------------------------------------------------


def split_neural(
    df: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Return (inner_train, inner_validation, full_train, validation).

    Inner train is seasons before 2024, inner validation is 2024, full
    train is all pre-2025 seasons and validation is 2025. Super-over rows
    and any season after 2025 are dropped, so 2026 can never enter.
    """
    full_train, validation = split_train_validation(df)
    year = (
        pl.col("match_date").dt.year()
        if df.schema.get("match_date") in (pl.Date, pl.Datetime)
        else pl.col("season_start_year")
    )
    inner_train = full_train.filter(year <= INNER_TRAIN_MAX_SEASON)
    inner_validation = full_train.filter(year == INNER_VALIDATION_SEASON)
    if inner_train.height == 0 or inner_validation.height == 0:
        raise ValueError("Inner train and inner validation splits must both be non-empty")
    return inner_train, inner_validation, full_train, validation


# ---------------------------------------------------------------------------
# Previous-delivery sequences (pure NumPy, leak-free by construction)
# ---------------------------------------------------------------------------

# Per-step numeric inputs, in order. The outcome class enters separately
# through an embedding.
SEQUENCE_NUMERIC_FEATURES: tuple[str, ...] = (
    "runs_total_scaled",
    "is_wicket",
    "is_legal",
    "same_batter",
    "same_bowler",
    "phase_powerplay",
    "phase_middle",
    "phase_death",
)


def _factorize(values: list) -> np.ndarray:
    codes: dict = {}
    out = np.empty(len(values), dtype=np.int32)
    for i, value in enumerate(values):
        out[i] = codes.setdefault(value, len(codes))
    return out


def build_sequences(df: pl.DataFrame) -> dict[str, np.ndarray]:
    """Previous-12-delivery sequence inputs for every row of ``df``.

    Rows are grouped by (match_id, innings_index) and ordered by
    delivery_index_in_innings. Row ``i`` receives the deliveries strictly
    before it in its innings, left-padded to ``SEQUENCE_LENGTH`` steps;
    ``seq_len`` counts the real steps. The current delivery's label and
    any future delivery can therefore never appear in a row's inputs.
    Arrays are returned aligned to the input frame's row order.
    """
    n_rows = df.height

    def codes(column: str) -> tuple[np.ndarray, list[str]]:
        """Integer codes + category labels without materialising strings.

        At multi-day scale (5.1M rows) ``to_list()`` on string columns
        OOMs the VM; categorical physical codes are equivalent for
        grouping/equality, which is all sequences need.
        """
        series = df[column]
        if series.dtype == pl.Categorical:
            # Global string cache: dtype categories span every string
            # column, so derive this column's mapping from its uniques.
            pairs = (
                pl.DataFrame({"value": series, "code": series.to_physical()}).unique().sort("code")
            )
            categories = [str(v) for v in pairs["value"].to_list()]
            codes_by_value = dict(zip(categories, pairs["code"].to_list(), strict=True))
            remap = {code: i for i, code in enumerate(pairs["code"].to_list())}
            physical = series.to_physical().to_numpy().astype(np.int32)
            lut = np.zeros(int(physical.max()) + 1 if len(physical) else 0, dtype=np.int32)
            for code, index in remap.items():
                lut[code] = index
            _ = codes_by_value
            return lut[physical], categories
        values = [str(v) for v in series.to_list()]
        categories = sorted(set(values))
        index = {value: i for i, value in enumerate(categories)}
        return np.array([index[v] for v in values], dtype=np.int32), categories

    match_codes, _ = codes("match_id")
    innings = df["innings_index"].to_numpy().astype(np.int32)
    delivery_index = df["delivery_index_in_innings"].to_numpy().astype(np.int32)
    order = np.lexsort((delivery_index, innings, match_codes)).astype(np.int32)
    del delivery_index

    label_codes, label_categories = codes("label_outcome_class")
    outcome_map = encode_outcomes(label_categories)
    outcome = outcome_map[label_codes][order]
    runs = df["label_runs_total"].to_numpy().astype(np.float32)[order]
    wicket = df["label_wicket"].cast(pl.Float32).to_numpy()[order]
    legal = df["label_is_legal"].cast(pl.Float32).to_numpy()[order]
    striker = codes("striker_id")[0][order]
    bowler = codes("bowler_id")[0][order]
    # Multi-day ball-age phases map onto the fixed GRU slots:
    # new_ball -> powerplay slot, old_ball -> death slot (Milestone 13);
    # ODI consolidation -> middle slot (Milestone 12).
    _phase_slot = {"new_ball": "powerplay", "old_ball": "death", "consolidation": "middle"}
    phase_codes, phase_categories = codes("phase")
    phase_one_hot = np.zeros((n_rows, len(PHASES)), dtype=np.float32)
    for code, category in enumerate(phase_categories):
        slot = _phase_slot.get(category, category)
        if slot in PHASES:
            phase_one_hot[phase_codes == code, PHASES.index(slot)] = 1.0
    phase_one_hot = phase_one_hot[order]

    base_numeric = np.column_stack(
        [np.clip(runs, 0.0, 9.0) / 6.0, wicket, legal, phase_one_hot]
    )  # (n, 6); same_batter/same_bowler inserted per row below

    seq_outcome_sorted = np.full((n_rows, SEQUENCE_LENGTH), PAD_OUTCOME_INDEX, dtype=np.int16)
    # float16 storage: at pooled multi-day scale this array is ~2 GB in
    # float32. Values are 0/1 flags and runs/6, so quantisation is
    # negligible; _batch casts back to float32.
    if n_rows > 3_000_000:
        import os

        os.makedirs("artifacts/.memmap", exist_ok=True)
        _path = os.path.join("artifacts/.memmap", f"cricket_seq_numeric_{os.getpid()}.npy")
        seq_numeric_sorted = np.lib.format.open_memmap(
            _path,
            mode="w+",
            dtype=np.float16,
            shape=(n_rows, SEQUENCE_LENGTH, len(SEQUENCE_NUMERIC_FEATURES)),
        )
        seq_numeric_sorted[:] = 0
    else:
        seq_numeric_sorted = np.zeros(
            (n_rows, SEQUENCE_LENGTH, len(SEQUENCE_NUMERIC_FEATURES)), dtype=np.float16
        )
    seq_len_sorted = np.zeros(n_rows, dtype=np.int16)

    group_key = match_codes[order].astype(np.int64) * 100 + innings[order]
    del match_codes, innings
    boundaries = np.flatnonzero(np.diff(group_key)) + 1
    starts = np.concatenate([[0], boundaries])
    ends = np.concatenate([boundaries, [n_rows]])
    pad = SEQUENCE_LENGTH
    for start, end in zip(starts, ends, strict=True):
        length = end - start
        # Window ending just before each row: padded[i:i+12] is the 12
        # deliveries before row i of the group (left-padded with PAD/0).
        padded_outcome = np.concatenate(
            [np.full(pad, PAD_OUTCOME_INDEX, dtype=np.int64), outcome[start:end]]
        )
        windows = np.lib.stride_tricks.sliding_window_view(padded_outcome, pad)[:length]
        seq_outcome_sorted[start:end] = windows

        padded_numeric = np.vstack(
            [np.zeros((pad, base_numeric.shape[1])), base_numeric[start:end]]
        )
        numeric_windows = np.lib.stride_tricks.sliding_window_view(padded_numeric, pad, axis=0)[
            :length
        ]  # (length, 6, 12)
        numeric_windows = np.transpose(numeric_windows, (0, 2, 1))  # (length, 12, 6)

        padded_striker = np.concatenate([np.full(pad, -1), striker[start:end]])
        striker_windows = np.lib.stride_tricks.sliding_window_view(padded_striker, pad)[:length]
        padded_bowler = np.concatenate([np.full(pad, -1), bowler[start:end]])
        bowler_windows = np.lib.stride_tricks.sliding_window_view(padded_bowler, pad)[:length]

        group_numeric = np.zeros((length, pad, len(SEQUENCE_NUMERIC_FEATURES)), dtype=np.float32)
        group_numeric[:, :, 0:3] = numeric_windows[:, :, 0:3]
        group_numeric[:, :, 3] = striker_windows == striker[start:end, None]
        group_numeric[:, :, 4] = bowler_windows == bowler[start:end, None]
        group_numeric[:, :, 5:8] = numeric_windows[:, :, 3:6]
        lengths = np.minimum(np.arange(length), pad)
        # Zero the padded steps (same_* flags would otherwise compare
        # against the -1 pad code; they are already False, but be explicit).
        pad_mask = np.arange(pad)[None, :] < (pad - lengths)[:, None]
        group_numeric[pad_mask] = 0.0
        seq_numeric_sorted[start:end] = group_numeric.astype(np.float16)
        seq_len_sorted[start:end] = lengths

    inverse = np.empty(n_rows, dtype=np.int32)
    inverse[order] = np.arange(n_rows)
    if isinstance(seq_numeric_sorted, np.memmap):
        import os

        _path = os.path.join("artifacts/.memmap", f"cricket_seq_numeric_inv_{os.getpid()}.npy")
        seq_numeric = np.lib.format.open_memmap(
            _path, mode="w+", dtype=np.float16, shape=seq_numeric_sorted.shape
        )
        for start in range(0, n_rows, 200_000):
            stop = min(start + 200_000, n_rows)
            seq_numeric[start:stop] = seq_numeric_sorted[inverse[start:stop]]
            seq_numeric.flush()
    else:
        seq_numeric = seq_numeric_sorted[inverse]
    return {
        "seq_outcome": seq_outcome_sorted[inverse],
        "seq_numeric": seq_numeric,
        "seq_len": seq_len_sorted[inverse],
    }


# ---------------------------------------------------------------------------
# Entity vocabularies (fit on a training frame only; unseen -> unknown)
# ---------------------------------------------------------------------------


def build_vocab(values: list) -> dict:
    """Map entity values to indices starting at 1; 0 is the unknown index."""
    return {value: i + 1 for i, value in enumerate(sorted({str(v) for v in values}))}


def encode_ids(values: list, vocab: dict) -> np.ndarray:
    """Encode entity values, mapping anything unseen to UNKNOWN_INDEX."""
    return np.array([vocab.get(str(v), UNKNOWN_INDEX) for v in values], dtype=np.int64)


def encode_ids_series(series: pl.Series, vocab: dict) -> np.ndarray:
    """encode_ids for a Polars series without materialising strings.

    At multi-day scale ``to_list()`` on 5.1M-row entity columns OOMs
    the VM; categorical physical codes plus the column's uniques give
    the identical mapping.
    """
    if series.dtype != pl.Categorical:
        return encode_ids(series.to_list(), vocab)
    pairs = pl.DataFrame({"value": series, "code": series.to_physical()}).unique()
    physical = series.to_physical().to_numpy().astype(np.int64)
    lut = np.zeros(int(physical.max()) + 1 if len(physical) else 0, dtype=np.int64)
    for value, code in zip(pairs["value"].to_list(), pairs["code"].to_list(), strict=True):
        lut[code] = vocab.get(str(value), UNKNOWN_INDEX)
    return lut[physical]


# ---------------------------------------------------------------------------
# Temperature scaling (pure NumPy/SciPy; fitted on inner validation only)
# ---------------------------------------------------------------------------


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Fit a single temperature minimising NLL of softmax(logits / T)."""
    from scipy.optimize import minimize_scalar

    def nll(log_temperature: float) -> float:
        scaled = logits / math.exp(log_temperature)
        log_probs = scaled - np.logaddexp.reduce(scaled, axis=1, keepdims=True)
        return float(-np.mean(log_probs[np.arange(len(y_true)), y_true]))

    result = minimize_scalar(nll, bounds=(-3.0, 2.3), method="bounded")
    return float(math.exp(result.x))


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Temperature-scaled probabilities from raw logits."""
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    return softmax(logits / temperature)


# ---------------------------------------------------------------------------
# Dataset assembly
# ---------------------------------------------------------------------------


def _prepare_arrays(
    df: pl.DataFrame,
    encoder: OneHotFeatureEncoder,
    vocabs: dict[str, dict],
    sequences: dict[str, np.ndarray],
    row_mask: np.ndarray,
) -> dict:
    """Model-ready NumPy arrays for the rows of ``df`` selected by mask."""
    subset = df.filter(pl.Series(row_mask))
    return {
        "tabular": encoder.transform(subset),
        "ids": {
            column: encode_ids(subset[column].to_list(), vocabs[column])
            for column, _ in ENTITY_COLUMNS
            if column in vocabs
        },
        "seq_outcome": sequences["seq_outcome"][row_mask],
        "seq_numeric": sequences["seq_numeric"][row_mask],
        "seq_len": sequences["seq_len"][row_mask],
        "y": encode_outcomes(subset["label_outcome_class"].to_list()),
    }


def _class_prior_logits(y: np.ndarray) -> np.ndarray:
    counts = np.bincount(y, minlength=len(OUTCOME_CLASSES)).astype(np.float64) + 1.0
    return np.log(counts / counts.sum())


# ---------------------------------------------------------------------------
# PyTorch model + training (torch imported lazily)
# ---------------------------------------------------------------------------


def _build_model(
    tabular_dim: int,
    vocab_sizes: dict[str, int],
    variant: str,
    config: dict,
    prior_logits: np.ndarray,
):
    torch = _require_torch()
    nn = torch.nn

    # Entity columns present in the checkpoint: pre-Milestone-8 models have
    # no competition embedding and must still load (bundle rollback path).
    entity_columns = tuple((column, dim) for column, dim in ENTITY_COLUMNS if column in vocab_sizes)

    class NextBallNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.variant = variant
            self.entity_columns = entity_columns
            self.embedding_dropout = config["embedding_dropout"]
            self.embeddings = nn.ModuleDict(
                {
                    column: nn.Embedding(vocab_sizes[column] + 1, dim, padding_idx=UNKNOWN_INDEX)
                    for column, dim in entity_columns
                }
            )
            for embedding in self.embeddings.values():
                nn.init.normal_(embedding.weight, std=0.05)
                with torch.no_grad():
                    embedding.weight[UNKNOWN_INDEX].zero_()
            embedding_dim = sum(dim for _, dim in entity_columns)
            input_dim = tabular_dim + embedding_dim
            if variant == "full":
                self.outcome_embedding = nn.Embedding(
                    len(OUTCOME_CLASSES) + 1,
                    config["outcome_embedding_dim"],
                    padding_idx=PAD_OUTCOME_INDEX,
                )
                self.gru = nn.GRU(
                    input_size=config["outcome_embedding_dim"] + len(SEQUENCE_NUMERIC_FEATURES),
                    hidden_size=config["gru_hidden"],
                    batch_first=True,
                )
                input_dim += config["gru_hidden"]
            hidden1, hidden2 = config["hidden_dims"]
            self.mlp = nn.Sequential(
                nn.Linear(input_dim, hidden1),
                nn.LayerNorm(hidden1),
                nn.GELU(),
                nn.Dropout(config["dropout"]),
                nn.Linear(hidden1, hidden2),
                nn.LayerNorm(hidden2),
                nn.GELU(),
                nn.Dropout(config["dropout"]),
            )
            self.head = nn.Linear(hidden2, len(OUTCOME_CLASSES))
            with torch.no_grad():
                self.head.bias.copy_(torch.tensor(prior_logits, dtype=torch.float32))

        def forward(self, tabular, ids, seq_outcome, seq_numeric, seq_len):
            parts = [tabular]
            for column, _ in self.entity_columns:
                entity_ids = ids[column]
                if self.training and self.embedding_dropout > 0:
                    drop = torch.rand_like(entity_ids, dtype=torch.float32)
                    entity_ids = torch.where(
                        drop < self.embedding_dropout,
                        torch.zeros_like(entity_ids),
                        entity_ids,
                    )
                parts.append(self.embeddings[column](entity_ids))
            if self.variant == "full":
                steps = torch.cat([self.outcome_embedding(seq_outcome), seq_numeric], dim=-1)
                lengths = seq_len.clamp(min=1).cpu()
                packed = nn.utils.rnn.pack_padded_sequence(
                    steps, lengths, batch_first=True, enforce_sorted=False
                )
                _, hidden = self.gru(packed)
                gru_out = hidden[-1]
                # Rows at innings start have no history: zero, not the
                # state after a dummy padded step.
                gru_out = gru_out * (seq_len > 0).unsqueeze(1).to(gru_out.dtype)
                parts.append(gru_out)
            return self.head(self.mlp(torch.cat(parts, dim=-1)))

    return NextBallNet()


def _to_tensors(data: dict) -> dict:
    """Zero-copy tensors where possible (pooled arrays are gigabytes).

    ``data`` may carry ``row_index``: tabular/ids/sequence arrays then
    cover a superset of rows and ``y`` covers only the selected subset;
    batch positions map through row_index. This lets inner/final phases
    share one prepared array set instead of copying per split.
    """

    torch = _require_torch()

    def _tensor(values) -> Any:
        array = np.asarray(values)
        if array.dtype in (np.float32, np.float16, np.int64, np.int32, np.int16):
            if array.flags.c_contiguous:
                return torch.from_numpy(array)
            return torch.from_numpy(np.ascontiguousarray(array))
        return torch.tensor(array)

    tensors = {
        "tabular": _tensor(data["tabular"]),
        "ids": {column: _tensor(values) for column, values in data["ids"].items()},
        "seq_outcome": _tensor(data["seq_outcome"]),
        "seq_numeric": _tensor(data["seq_numeric"]),
        "seq_len": _tensor(data["seq_len"]),
        "y": torch.tensor(np.asarray(data["y"], dtype=np.int64)),
    }
    if data.get("row_index") is not None:
        tensors["row_index"] = torch.tensor(np.asarray(data["row_index"], dtype=np.int64))
    return tensors


def _batch(tensors: dict, index) -> tuple:
    rows = tensors["row_index"][index] if "row_index" in tensors else index
    return (
        tensors["tabular"][rows].float(),
        {column: values[rows].long() for column, values in tensors["ids"].items()},
        tensors["seq_outcome"][rows].long(),
        tensors["seq_numeric"][rows].float(),
        tensors["seq_len"][rows].long(),
    )


def _predict_logits(model, data: dict, batch_size: int = 4096) -> np.ndarray:
    torch = _require_torch()
    tensors = _to_tensors(data)
    model.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(data["y"]), batch_size):
            index = torch.arange(start, min(start + batch_size, len(data["y"])))
            chunks.append(model(*_batch(tensors, index)).numpy())
    return np.vstack(chunks).astype(np.float64)


def _train_one(
    seed: int,
    variant: str,
    train_data: dict,
    validation_data: dict | None,
    tabular_dim: int,
    vocab_sizes: dict[str, int],
    config: dict,
    max_epochs: int,
    patience: int,
    label: str,
) -> dict:
    """Train one seed. With validation data, early-stop on its log loss and
    restore the best-epoch weights; without, train exactly max_epochs."""
    torch = _require_torch()
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32))
    generator = torch.Generator().manual_seed(seed)

    model = _build_model(
        tabular_dim, vocab_sizes, variant, config, _class_prior_logits(train_data["y"])
    )
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )

    def lr_factor(epoch: int) -> float:
        warmup = 1.0
        if epoch < warmup:
            return (epoch + 1) / (warmup + 1)
        progress = (epoch - warmup) / max(1, max_epochs - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lr_factor)
    loss_fn = torch.nn.CrossEntropyLoss()
    tensors = _to_tensors(train_data)
    n_train = len(train_data["y"])
    batch_size = config["batch_size"]

    history: list[dict] = []
    best_epoch = max_epochs
    best_val_log_loss = math.inf
    best_state = None
    epochs_without_improvement = 0
    started = time.monotonic()
    for epoch in range(1, max_epochs + 1):
        model.train()
        permutation = torch.randperm(n_train, generator=generator)
        total_loss = 0.0
        for start in range(0, n_train, batch_size):
            index = permutation[start : start + batch_size]
            optimiser.zero_grad()
            logits = model(*_batch(tensors, index))
            loss = loss_fn(logits, tensors["y"][index])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            total_loss += float(loss.detach()) * len(index)
        scheduler.step()
        entry = {"epoch": epoch, "train_log_loss": total_loss / n_train}
        if validation_data is not None:
            val_logits = _predict_logits(model, validation_data)
            val_probs = softmax(val_logits)
            picked = np.clip(
                val_probs[np.arange(len(validation_data["y"])), validation_data["y"]],
                1e-15,
                1.0,
            )
            entry["validation_log_loss"] = float(-np.mean(np.log(picked)))
            if entry["validation_log_loss"] < best_val_log_loss - 1e-5:
                best_val_log_loss = entry["validation_log_loss"]
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
        history.append(entry)
        if not all(math.isfinite(entry[k]) for k in entry if k.endswith("_log_loss")):
            log_event(
                logger,
                logging.ERROR,
                "train.loss_not_finite",
                "training loss is NaN or infinite; the model is not learning",
                label=label,
                seed=seed,
                epoch=epoch,
            )
        message = (
            f"{label} seed={seed} epoch {epoch}/{max_epochs} train {entry['train_log_loss']:.4f}"
        )
        if "validation_log_loss" in entry:
            message += f" inner-val {entry['validation_log_loss']:.4f}"
        log_event(logger, logging.INFO, "job.progress", message)
        if validation_data is not None and epochs_without_improvement >= patience:
            log_event(
                logger,
                logging.INFO,
                "job.progress",
                f"{label} seed={seed} early stop at epoch {epoch}",
            )
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    result = {
        "seed": seed,
        "variant": variant,
        "best_epoch": best_epoch,
        "history": history,
        "runtime_seconds": time.monotonic() - started,
        "model": model,
    }
    if validation_data is not None:
        result["validation_logits"] = _predict_logits(model, validation_data)
        result["validation_log_loss"] = best_val_log_loss
    return result


# ---------------------------------------------------------------------------
# Full Milestone 4 run
# ---------------------------------------------------------------------------


def _load_milestone3_predictions(
    path: Path, validation: pl.DataFrame
) -> dict[str, np.ndarray] | None:
    """Milestone 3 validation probabilities aligned to ``validation`` rows.

    Returns None if the artifact is absent or misaligned; alignment is
    verified by delivery_id and by reproducing the reported log losses.
    """
    if not path.is_file():
        return None
    frame = pl.read_parquet(path)
    if frame.height != validation.height:
        return None
    joined = validation.select("delivery_id").join(frame, on="delivery_id", how="left")
    if joined.height != validation.height or joined["m2_p_0"].null_count() > 0:
        return None
    predictions = {}
    for slug, name in (("m1", "M1 phase-only"), ("m2", "M2 logistic"), ("m3", "M3 LightGBM")):
        columns = [f"{slug}_p_{outcome}" for outcome in OUTCOME_CLASSES]
        if not all(column in joined.columns for column in columns):
            return None
        predictions[name] = joined.select(columns).to_numpy().astype(np.float64)
    y_val = encode_outcomes(validation["label_outcome_class"].to_list())
    for name, expected in MILESTONE3_LOG_LOSS.items():
        proba = predictions[name]
        picked = np.clip(proba[np.arange(len(y_val)), y_val], 1e-15, 1.0)
        if abs(float(-np.mean(np.log(picked))) - expected) > 5e-5:
            return None
    return predictions


def train_neural(
    df: pl.DataFrame,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    config: dict | None = None,
    milestone3_predictions_path: str | Path | None = None,
    feature_columns: list[str] | None = None,
    variants_to_run: tuple[str, ...] = VARIANTS,
    reference_predictions: dict[str, np.ndarray] | None = None,
    reference_name: str = "M2 logistic",
    reference_source_label: str | None = None,
) -> dict:
    """Run the full predeclared Milestone 4 protocol on an eligible frame.

    Milestone 6 enrichment ablations reuse this protocol unchanged with
    ``feature_columns`` extended by the enrichment columns, a single
    (primary) variant, and the Milestone 4 ensemble as the bootstrap
    reference. Defaults reproduce Milestone 4 exactly.
    """
    feature_columns = list(feature_columns or MODEL_FEATURE_COLUMNS)
    torch = _require_torch()
    config = {**NEURAL_CONFIG, **(config or {})}
    started = time.monotonic()

    inner_train, inner_validation, full_train, validation = split_neural(df)
    if df.schema.get("match_date") in (pl.Date, pl.Datetime):
        eligible = df.filter(
            (pl.col("match_date").dt.year() <= VALIDATION_SEASON) & (~pl.col("is_super_over"))
        )
        seasons = eligible["match_date"].dt.year().to_numpy()
    else:
        eligible = df.filter(
            (pl.col("season_start_year") <= VALIDATION_SEASON) & (~pl.col("is_super_over"))
        )
        seasons = eligible["season_start_year"].to_numpy()
    sequences = build_sequences(eligible)
    masks = {
        "inner_train": seasons <= INNER_TRAIN_MAX_SEASON,
        "inner_validation": seasons == INNER_VALIDATION_SEASON,
        "full_train": seasons <= INNER_VALIDATION_SEASON,
        "validation": seasons == VALIDATION_SEASON,
    }
    frames = {
        "inner_train": inner_train,
        "inner_validation": inner_validation,
        "full_train": full_train,
        "validation": validation,
    }
    for name, frame in frames.items():
        assert int(masks[name].sum()) == frame.height, name

    y_val = encode_outcomes(validation["label_outcome_class"].to_list())
    runs_val = validation["label_runs_total"].to_numpy().astype(np.float64)
    mean_runs = conditional_mean_runs(
        full_train, encode_outcomes(full_train["label_outcome_class"].to_list())
    )
    match_ids = np.array(validation["match_id"].to_list())

    # Inner phase: encoder/vocabularies fit on inner train only.
    inner_encoder = OneHotFeatureEncoder(feature_columns).fit(inner_train)
    inner_vocabs = {
        column: build_vocab(inner_train[column].to_list())
        for column, _ in ENTITY_COLUMNS
        if column in inner_train.columns
    }
    inner_vocab_sizes = {column: len(vocab) for column, vocab in inner_vocabs.items()}
    inner_data = {
        name: _prepare_arrays(eligible, inner_encoder, inner_vocabs, sequences, masks[name])
        for name in ("inner_train", "inner_validation")
    }
    inner_tabular_dim = inner_data["inner_train"]["tabular"].shape[1]

    # Final phase: encoder/vocabularies refit on all pre-2025 data.
    final_encoder = OneHotFeatureEncoder(feature_columns).fit(full_train)
    final_vocabs = {
        column: build_vocab(full_train[column].to_list())
        for column, _ in ENTITY_COLUMNS
        if column in full_train.columns
    }
    final_vocab_sizes = {column: len(vocab) for column, vocab in final_vocabs.items()}
    final_data = {
        name: _prepare_arrays(eligible, final_encoder, final_vocabs, sequences, masks[name])
        for name in ("full_train", "validation")
    }
    # Encoded width can differ between phases: the one-hot encoder keeps
    # categories seen >=100 times in its own training frame.
    tabular_dim = final_data["full_train"]["tabular"].shape[1]

    variants: dict[str, dict] = {}
    checkpoints: dict[str, dict] = {}
    for variant in variants_to_run:
        inner_runs = []
        for seed in seeds:
            run = _train_one(
                seed,
                variant,
                inner_data["inner_train"],
                inner_data["inner_validation"],
                inner_tabular_dim,
                inner_vocab_sizes,
                config,
                max_epochs=config["max_epochs"],
                patience=config["patience"],
                label=f"inner {variant}",
            )
            temperature = fit_temperature(
                run["validation_logits"], inner_data["inner_validation"]["y"]
            )
            inner_runs.append(
                {
                    "seed": seed,
                    "best_epoch": run["best_epoch"],
                    "inner_log_loss": run["validation_log_loss"],
                    "temperature": temperature,
                    "runtime_seconds": run["runtime_seconds"],
                    "history": run["history"],
                }
            )
        selected_epochs = int(np.median([run["best_epoch"] for run in inner_runs]))
        log_event(
            logger,
            logging.INFO,
            "job.progress",
            f"{variant}: inner best epochs "
            f"{[run['best_epoch'] for run in inner_runs]}, "
            f"selected {selected_epochs} for final training",
        )

        final_runs = []
        validation_logits = []
        for inner_run, seed in zip(inner_runs, seeds, strict=True):
            run = _train_one(
                seed,
                variant,
                final_data["full_train"],
                None,
                tabular_dim,
                final_vocab_sizes,
                config,
                max_epochs=selected_epochs,
                patience=config["patience"],
                label=f"final {variant}",
            )
            logits = _predict_logits(run["model"], final_data["validation"])
            validation_logits.append(logits)
            checkpoints[f"{variant}_seed{seed}"] = run["model"].state_dict()
            per_seed = summarise(y_val, softmax(logits), runs_val, mean_runs)
            final_runs.append(
                {
                    "seed": seed,
                    "temperature": inner_run["temperature"],
                    "runtime_seconds": run["runtime_seconds"],
                    "validation_log_loss_raw": per_seed["log_loss"],
                }
            )

        raw_ensemble = np.mean([softmax(logits) for logits in validation_logits], axis=0)
        scaled_ensemble = np.mean(
            [
                apply_temperature(logits, run["temperature"])
                for logits, run in zip(validation_logits, final_runs, strict=True)
            ],
            axis=0,
        )
        variants[variant] = {
            "inner_runs": inner_runs,
            "selected_epochs": selected_epochs,
            "final_runs": final_runs,
            "predictions_raw": raw_ensemble,
            "predictions": scaled_ensemble,
            "metrics_raw": summarise(y_val, raw_ensemble, runs_val, mean_runs),
            "metrics": summarise(y_val, scaled_ensemble, runs_val, mean_runs),
        }

    reference = reference_predictions
    reference_source = reference_source_label or "supplied reference predictions"
    if reference is None and milestone3_predictions_path is not None:
        reference = _load_milestone3_predictions(Path(milestone3_predictions_path), validation)
    if reference is None:
        # Regenerate logistic deterministically; M1/M3 fall back to the
        # Milestone 3 reported log losses for the comparison table.
        from cricket_predictor.models.train import LogisticModel

        logistic = LogisticModel(MODEL_FEATURE_COLUMNS).fit(
            full_train, encode_outcomes(full_train["label_outcome_class"].to_list())
        )
        reference = {"M2 logistic": logistic.predict_proba(validation)}
        reference_source = "regenerated logistic (Milestone 3 artifact absent/misaligned)"
    elif milestone3_predictions_path is not None and reference_predictions is None:
        reference_source = "artifacts/milestone-3/validation_predictions.parquet (aligned)"

    reference_metrics = {
        name: summarise(y_val, proba, runs_val, mean_runs) for name, proba in reference.items()
    }
    primary = variants[PRIMARY_VARIANT]
    bootstrap_vs_logistic = bootstrap_log_loss_diff(
        y_val, primary["predictions"], reference[reference_name], match_ids
    )

    return {
        "config": {k: list(v) if isinstance(v, tuple) else v for k, v in config.items()},
        "seeds": list(seeds),
        "tabular_dim": int(tabular_dim),
        "vocab_sizes": final_vocab_sizes,
        "inner_train_rows": inner_train.height,
        "inner_validation_rows": inner_validation.height,
        "train_rows": full_train.height,
        "train_matches": full_train["match_id"].n_unique(),
        "validation_rows": validation.height,
        "validation_matches": validation["match_id"].n_unique(),
        "variants": variants,
        "checkpoints": checkpoints,
        "reference_metrics": reference_metrics,
        "reference_source": reference_source,
        "bootstrap_vs_logistic": bootstrap_vs_logistic,
        "bootstrap_vs_reference": bootstrap_vs_logistic,
        "reference_name": reference_name,
        "feature_columns": feature_columns,
        "y_validation": y_val,
        "validation_frame": validation,
        "runtime_seconds": time.monotonic() - started,
        "torch_version": torch.__version__,
        "torch_threads": torch.get_num_threads(),
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _fmt(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def render_neural_report(outcome: dict) -> str:
    """Render the committed Milestone 4 report from a real training run."""
    variants = outcome["variants"]
    primary = variants[PRIMARY_VARIANT]
    primary_metrics = primary["metrics"]
    logistic_metrics = outcome["reference_metrics"]["M2 logistic"]
    logistic_log_loss = logistic_metrics["log_loss"]
    gate_passed = primary_metrics["log_loss"] < logistic_log_loss
    calibration_comparable = primary_metrics["binned_ece"] <= logistic_metrics["binned_ece"] + 0.002
    ship = gate_passed and calibration_comparable
    boot = outcome["bootstrap_vs_logistic"]
    config = outcome["config"]

    if ship:
        verdict = (
            f"**Gate passed:** the neural ensemble log loss "
            f"{_fmt(primary_metrics['log_loss'])} beats logistic regression "
            f"{_fmt(logistic_log_loss)} on the 2025 validation split with "
            f"comparable calibration (binned ECE "
            f"{_fmt(primary_metrics['binned_ece'])} vs "
            f"{_fmt(logistic_metrics['binned_ece'])}). Recommendation: the "
            "neural model becomes the production candidate, subject to the "
            "sealed 2026 final test at design freeze."
        )
    elif gate_passed:
        verdict = (
            f"**Gate not passed on calibration:** the neural ensemble log "
            f"loss {_fmt(primary_metrics['log_loss'])} beats logistic "
            f"regression {_fmt(logistic_log_loss)}, but binned ECE "
            f"{_fmt(primary_metrics['binned_ece'])} is materially worse than "
            f"logistic's {_fmt(logistic_metrics['binned_ece'])}. "
            "Recommendation: do not ship yet; logistic remains the "
            "production candidate until calibration is fixed without "
            "touching the validation season."
        )
    else:
        verdict = (
            f"**Gate NOT passed (negative result):** the neural ensemble log "
            f"loss {_fmt(primary_metrics['log_loss'])} does not beat logistic "
            f"regression {_fmt(logistic_log_loss)} on the 2025 validation "
            "split. Recommendation: logistic regression remains the "
            "production candidate and the neural model stays an experiment. "
            "No further tuning against the 2025 season was done to chase "
            "the gate; that would contaminate the validation split."
        )

    lines = [
        "# Milestone 4 — Neural model",
        "",
        "Generated by `cricket-predictor train-neural` from "
        "`data/processed/features.parquet`. Numbers below are from the real "
        "run; regenerate rather than editing by hand.",
        "",
        "## Protocol",
        "",
        f"- Inner split for early stopping and temperature scaling: train on "
        f"seasons before 2024 ({outcome['inner_train_rows']:,} deliveries), "
        f"inner-validate on 2024 ({outcome['inner_validation_rows']:,} "
        "deliveries).",
        f"- Final models retrain on all pre-2025 seasons "
        f"({outcome['train_rows']:,} deliveries, "
        f"{outcome['train_matches']:,} matches) for the median inner-selected "
        "epoch count, then evaluate on the 2025 validation season "
        f"({outcome['validation_rows']:,} deliveries, "
        f"{outcome['validation_matches']:,} matches) once per predeclared "
        "variant.",
        "- Final test: 2026 season, **untouched** — the training command "
        "filters `season_start_year <= 2025` in the lazy scan, so 2026 rows "
        "are never loaded, exactly as in Milestone 3.",
        "- Super-over deliveries are excluded from training and evaluation.",
        "- Target: the same 10-class simplified outcome as Milestone 3 "
        "(`0`-`6`, `wicket`, `wide`, `no_ball`). The conditional-head target "
        "of PLAN.md Section 5 is deferred.",
        "- Predeclared primary model: full embeddings + tabular MLP + GRU, "
        f"{len(outcome['seeds'])}-seed ensemble (seeds "
        f"{', '.join(str(s) for s in outcome['seeds'])}), "
        "temperature-scaled with temperatures fitted on 2024 inner "
        "validation. The raw ensemble and the no-GRU variant are reported "
        "descriptively; neither was selected using 2025 results.",
        "- Gate (updated by Milestone 3 evidence): ship only if the neural "
        "model beats logistic regression (2025 log loss 1.6060), not just "
        "LightGBM, with calibration at least comparable.",
        f"- Milestone 3 reference predictions: {outcome['reference_source']}.",
        "",
        "## Inner validation (2024, early stopping + temperature)",
        "",
        "| Variant | Seed | Best epoch | Inner log loss | Temperature |",
        "|---|---:|---:|---:|---:|",
    ]
    for variant in VARIANTS:
        for run in variants[variant]["inner_runs"]:
            lines.append(
                f"| {variant} | {run['seed']} | {run['best_epoch']} | "
                f"{_fmt(run['inner_log_loss'])} | {_fmt(run['temperature'], 3)} |"
            )
    for variant in VARIANTS:
        losses = np.array([run["inner_log_loss"] for run in variants[variant]["inner_runs"]])
        spread = float(losses.std(ddof=1)) if len(losses) > 1 else 0.0
        lines.append(
            f"| {variant} mean ± sd | | selected "
            f"{variants[variant]['selected_epochs']} epochs | "
            f"{_fmt(float(losses.mean()))} ± {_fmt(spread)} | |"
        )

    lines += [
        "",
        "## Results (2025 validation, identical rows for every model)",
        "",
        "| Model | Log loss | Δ vs logistic | Brier wicket | Brier boundary | "
        "Mean |cal. error| | Binned ECE | Exp. runs RMSE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    reference_order = ["M1 phase-only", "M2 logistic", "M3 LightGBM"]
    for name in reference_order:
        if name in outcome["reference_metrics"]:
            metrics = outcome["reference_metrics"][name]
            lines.append(
                f"| {name} (Milestone 3) | {_fmt(metrics['log_loss'])} | "
                f"{metrics['log_loss'] - logistic_log_loss:+.4f} | "
                f"{_fmt(metrics['brier_wicket'])} | "
                f"{_fmt(metrics['brier_boundary'])} | "
                f"{_fmt(metrics['mean_abs_calibration_error'])} | "
                f"{_fmt(metrics['binned_ece'])} | "
                f"{_fmt(metrics['expected_runs_rmse'])} |"
            )
        elif name in MILESTONE3_LOG_LOSS:
            lines.append(
                f"| {name} (Milestone 3, reported) | "
                f"{_fmt(MILESTONE3_LOG_LOSS[name])} | "
                f"{MILESTONE3_LOG_LOSS[name] - logistic_log_loss:+.4f} | — | — | — | — | — |"
            )
    labels = {
        "full": "M4 neural full (primary, temp.-scaled ensemble)",
        "no_gru": "M4 neural no-GRU (ablation, temp.-scaled ensemble)",
    }
    for variant in VARIANTS:
        metrics = variants[variant]["metrics"]
        lines.append(
            f"| {labels[variant]} | {_fmt(metrics['log_loss'])} | "
            f"{metrics['log_loss'] - logistic_log_loss:+.4f} | "
            f"{_fmt(metrics['brier_wicket'])} | {_fmt(metrics['brier_boundary'])} | "
            f"{_fmt(metrics['mean_abs_calibration_error'])} | "
            f"{_fmt(metrics['binned_ece'])} | {_fmt(metrics['expected_runs_rmse'])} |"
        )
        raw = variants[variant]["metrics_raw"]
        lines.append(
            f"| {labels[variant].replace('temp.-scaled', 'raw')} | "
            f"{_fmt(raw['log_loss'])} | {raw['log_loss'] - logistic_log_loss:+.4f} | "
            f"{_fmt(raw['brier_wicket'])} | {_fmt(raw['brier_boundary'])} | "
            f"{_fmt(raw['mean_abs_calibration_error'])} | {_fmt(raw['binned_ece'])} | "
            f"{_fmt(raw['expected_runs_rmse'])} |"
        )
    per_seed = ", ".join(
        f"seed {run['seed']}: {_fmt(run['validation_log_loss_raw'])}"
        for run in primary["final_runs"]
    )
    lines += [
        "",
        f"Primary per-seed raw 2025 log losses (descriptive only; no seed "
        f"was selected on 2025): {per_seed}.",
        "",
        verdict,
        "",
        "Match-level bootstrap (1,000 resamples of whole validation "
        "matches, seed 42) for primary-minus-logistic log-loss difference; "
        f"negative means the neural model beats logistic: mean Δ "
        f"{boot['mean_diff']:+.4f}, 95% CI [{boot['ci_95_low']:+.4f}, "
        f"{boot['ci_95_high']:+.4f}], P(Δ < 0) = "
        f"{boot['prob_diff_below_zero']:.3f}.",
        "",
        "## Calibration by outcome class (primary neural ensemble)",
        "",
        "| Outcome | Predicted mean | Observed rate | Abs. error |",
        "|---|---:|---:|---:|",
    ]
    for row in primary_metrics["calibration_by_class"]:
        lines.append(
            f"| {row['outcome']} | {_fmt(row['predicted_mean'])} | "
            f"{_fmt(row['observed_rate'])} | {_fmt(row['abs_error'])} |"
        )

    gru_delta = variants["no_gru"]["metrics"]["log_loss"] - primary_metrics["log_loss"]
    lines += [
        "",
        "## Interpretation",
        "",
        f"The GRU ablation: removing the previous-12-delivery GRU changes "
        f"2025 log loss by {gru_delta:+.4f} relative to the full model "
        "(positive means the GRU helps). Variant comparison on 2025 is "
        "descriptive; the predeclared primary gate is the full model "
        "against logistic regression.",
        "",
        "Embeddings give the model player/venue/team identity beyond the "
        "shrunk career/form rates that logistic regression sees, and the "
        "GRU sees the exact recent-ball sequence rather than prev-6/12 "
        "summaries. Whether that extra signal beats a well-regularised "
        "linear model on largely rate-based features is precisely what "
        "the gate tests; the verdict above is the answer on this split, "
        "with the bootstrap interval as the honest uncertainty.",
        "",
        "## Model and hyperparameters",
        "",
        f"- Embeddings: batter/bowler 16-dim, venue/teams 8-dim, unknown "
        f"index for unseen entities, embedding dropout "
        f"{config['embedding_dropout']} to unknown during training. "
        f"Vocabulary sizes (final training): "
        + ", ".join(f"{column} {outcome['vocab_sizes'][column]}" for column, _ in ENTITY_COLUMNS)
        + ".",
        f"- Tabular MLP: {outcome['tabular_dim']} encoded features (same "
        "train-only preprocessing as M2 logistic) concatenated with "
        f"embeddings; hidden layers {config['hidden_dims']}, LayerNorm, "
        f"GELU, dropout {config['dropout']}.",
        f"- GRU: hidden {config['gru_hidden']}, over the previous "
        f"{SEQUENCE_LENGTH} deliveries of the same innings; per-step "
        "outcome embedding (8-dim) plus runs, wicket/legal flags, "
        "same-batter/same-bowler flags and phase. Padded/masked at "
        "innings start; the current delivery is never in its own sequence.",
        f"- Training: AdamW, learning rate {config['learning_rate']} "
        "(1-epoch warmup, cosine decay), weight decay "
        f"{config['weight_decay']}, batch size {config['batch_size']}, "
        f"max {config['max_epochs']} epochs with early-stopping patience "
        f"{config['patience']} on 2024 inner validation, gradient clipping "
        "1.0, output bias initialised to train class priors. No class "
        "weighting, no label smoothing.",
        f"- Runtime: {outcome['runtime_seconds']:.0f}s total on this "
        f"machine (torch {outcome['torch_version']}, "
        f"{outcome['torch_threads']} threads), including inner and final "
        "training for both variants and all seeds.",
        "",
        "## Limitations",
        "",
        "- One validation season (74 matches) is a small, era-specific "
        "sample; the match-level bootstrap interval above is the honest "
        "uncertainty. Rolling-origin evaluation by season is still to come.",
        "- The simplified 10-class target folds wides/no-balls/wickets/runs "
        "combinations into single classes; the conditional-head model "
        "(PLAN.md Section 5) should represent co-occurring events better "
        "and remains deferred.",
        "- Temperature scaling and epoch selection rest on a single inner "
        "season (2024); rolling-origin inner folds would be sturdier.",
        "- Recent form is still raw previous-window rates, not the "
        "context-adjusted residual form of PLAN.md Section 6; weather and "
        "tracking features are Milestone 6 ablations.",
        "- PyTorch is an optional extra (`neural`) so CI and the base "
        "package stay light; neural tests skip when torch is absent.",
        "",
    ]
    return "\n".join(lines)


def train_neural_from_parquet(
    input_path: str | Path = "data/processed/features.parquet",
    output_dir: str | Path = "artifacts/milestone-4",
    report_path: str | Path = "reports/milestone-4-neural.md",
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    max_epochs: int | None = None,
    patience: int | None = None,
    batch_size: int | None = None,
    threads: int | None = None,
    milestone3_predictions_path: str | Path | None = (
        "artifacts/milestone-3/validation_predictions.parquet"
    ),
) -> dict:
    """Train the neural model, write local artifacts and the report.

    The lazy scan filters to seasons up to 2025 before collecting, so 2026
    final-test rows are never loaded.
    """
    torch = _require_torch()
    if threads is not None:
        torch.set_num_threads(threads)
    config = dict(NEURAL_CONFIG)
    if max_epochs is not None:
        config["max_epochs"] = max_epochs
    if patience is not None:
        config["patience"] = patience
    if batch_size is not None:
        config["batch_size"] = batch_size

    df = (
        pl.scan_parquet(input_path)
        .filter((pl.col("match_date") < pl.date(2026, 1, 1)) & (~pl.col("is_super_over")))
        .collect()
    )
    outcome = train_neural(
        df,
        seeds=seeds,
        config=config,
        milestone3_predictions_path=milestone3_predictions_path,
    )

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for name, state in outcome["checkpoints"].items():
        torch.save(state, output / f"{name}.pt")

    validation = outcome["validation_frame"]
    prediction_frame = validation.select(
        ["delivery_id", "match_id", "match_date", "label_outcome_class", "label_runs_total"]
    )
    for variant in VARIANTS:
        for suffix, key in (("", "predictions"), ("_raw", "predictions_raw")):
            proba = outcome["variants"][variant][key]
            assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)
            for i, outcome_class in enumerate(OUTCOME_CLASSES):
                prediction_frame = prediction_frame.with_columns(
                    pl.Series(f"m4_{variant}{suffix}_p_{outcome_class}", proba[:, i])
                )
    prediction_frame.write_parquet(output / "validation_predictions.parquet")

    summary = {
        key: outcome[key]
        for key in (
            "config",
            "seeds",
            "tabular_dim",
            "vocab_sizes",
            "inner_train_rows",
            "inner_validation_rows",
            "train_rows",
            "train_matches",
            "validation_rows",
            "validation_matches",
            "reference_source",
            "bootstrap_vs_logistic",
            "runtime_seconds",
            "torch_version",
            "torch_threads",
        )
    }
    summary["variants"] = {}
    for variant in VARIANTS:
        data = outcome["variants"][variant]
        summary["variants"][variant] = {
            "selected_epochs": data["selected_epochs"],
            "inner_runs": [
                {k: v for k, v in run.items() if k != "history"} for run in data["inner_runs"]
            ],
            "final_runs": data["final_runs"],
            "metrics": {k: v for k, v in data["metrics"].items() if k != "calibration_by_class"},
            "metrics_raw": {
                k: v for k, v in data["metrics_raw"].items() if k != "calibration_by_class"
            },
            "calibration_by_class": data["metrics"]["calibration_by_class"],
        }
    summary["reference_metrics"] = {
        name: {k: v for k, v in metrics.items() if k != "calibration_by_class"}
        for name, metrics in outcome["reference_metrics"].items()
    }
    primary_log_loss = outcome["variants"][PRIMARY_VARIANT]["metrics"]["log_loss"]
    summary["gate_passed"] = bool(
        primary_log_loss < outcome["reference_metrics"]["M2 logistic"]["log_loss"]
    )
    (output / "metrics.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    report = Path(report_path)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(render_neural_report(outcome))

    summary["report_path"] = str(report)
    summary["output_dir"] = str(output)
    return summary
