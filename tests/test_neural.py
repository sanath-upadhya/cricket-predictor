"""Milestone 4 neural model tests.

Sequence construction, splits, vocabularies and temperature scaling are
pure NumPy and tested unconditionally. Model/training tests skip when
PyTorch (the optional ``neural`` extra) is not installed, so CI stays
light.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from cricket_predictor.evaluation.metrics import OUTCOME_CLASSES
from cricket_predictor.models.neural import (
    ENTITY_COLUMNS,
    PAD_OUTCOME_INDEX,
    SEQUENCE_LENGTH,
    apply_temperature,
    build_sequences,
    build_vocab,
    encode_ids,
    fit_temperature,
    softmax,
    split_neural,
)


def _frame(rows: list[dict]) -> pl.DataFrame:
    defaults = {
        "match_id": "m1",
        "match_date": "2024-04-01",
        "season_start_year": 2024,
        "is_super_over": False,
        "innings_index": 1,
        "delivery_index_in_innings": 1,
        "striker_id": "bat1",
        "bowler_id": "bowl1",
        "venue_id": "venue1",
        "batting_team": "Team A",
        "bowling_team": "Team B",
        "phase": "powerplay",
        "label_outcome_class": "1",
        "label_runs_total": 1,
        "label_wicket": False,
        "label_is_legal": True,
    }
    return pl.DataFrame([{**defaults, **row} for row in rows])


def _innings(outcomes: list[str], **overrides) -> pl.DataFrame:
    rows = []
    for i, outcome in enumerate(outcomes):
        rows.append(
            {
                "delivery_index_in_innings": i + 1,
                "label_outcome_class": outcome,
                "label_runs_total": int(outcome) if outcome.isdigit() else 1,
                "label_wicket": outcome == "wicket",
                "label_is_legal": outcome not in {"wide", "no_ball"},
                **overrides,
            }
        )
    return _frame(rows)


def test_sequence_contains_only_previous_deliveries() -> None:
    outcomes = ["0", "1", "4", "wicket", "6", "wide"]
    sequences = build_sequences(_innings(outcomes))
    seq_outcome = sequences["seq_outcome"]
    seq_len = sequences["seq_len"]
    assert seq_len.tolist() == [0, 1, 2, 3, 4, 5]
    # First ball of the innings: all padding.
    assert (seq_outcome[0] == PAD_OUTCOME_INDEX).all()
    # Row i ends with outcome i-1 and never contains outcome i at its
    # final real step.
    for i in range(1, len(outcomes)):
        real = seq_outcome[i, SEQUENCE_LENGTH - seq_len[i] :]
        expected = [OUTCOME_CLASSES.index(o) for o in outcomes[:i]]
        assert real.tolist() == expected


def test_sequence_leakage_current_and_future_labels() -> None:
    outcomes = ["1"] * 20
    baseline = build_sequences(_innings(outcomes))
    # Flip the current delivery (index 15) and a future one (index 18).
    altered = list(outcomes)
    altered[15] = "6"
    altered[18] = "wicket"
    changed = build_sequences(_innings(altered))
    # Rows up to and including 15 must be identical: neither their own
    # label nor any future label is in their sequence inputs.
    for key in ("seq_outcome", "seq_numeric", "seq_len"):
        assert np.array_equal(baseline[key][:16], changed[key][:16]), key
    # Row 16 does see delivery 15 as history, so it must change.
    assert not np.array_equal(baseline["seq_outcome"][16], changed["seq_outcome"][16])


def test_sequence_padding_masking_and_same_player_flags() -> None:
    frame = _innings(["1", "2", "0"])
    frame = frame.with_columns(
        pl.Series("striker_id", ["bat1", "bat2", "bat1"]),
        pl.Series("bowler_id", ["bowl1", "bowl1", "bowl2"]),
    )
    sequences = build_sequences(frame)
    numeric = sequences["seq_numeric"]
    # Padded steps are exactly zero.
    assert (numeric[0] == 0).all()
    assert (numeric[1, : SEQUENCE_LENGTH - 1] == 0).all()
    # Row 2 (striker bat1, bowler bowl2): history steps are deliveries
    # 1 (bat1/bowl1) and 2 (bat2/bowl1).
    history = numeric[2, SEQUENCE_LENGTH - 2 :]
    same_batter, same_bowler = history[:, 3], history[:, 4]
    assert same_batter.tolist() == [1.0, 0.0]
    assert same_bowler.tolist() == [0.0, 0.0]
    # Runs/wicket/legal/phase inputs of the history steps.
    assert history[0, 0] == pytest.approx(1 / 6)
    assert history[1, 0] == pytest.approx(2 / 6)
    assert history[:, 5].tolist() == [1.0, 1.0]  # powerplay


def test_sequence_does_not_cross_innings_or_matches() -> None:
    first = _innings(["4", "4", "4"], match_id="m1", innings_index=1)
    second = _innings(["6", "6"], match_id="m1", innings_index=2)
    other_match = _innings(["0"], match_id="m2", innings_index=1)
    frame = pl.concat([first, second, other_match])
    sequences = build_sequences(frame)
    assert sequences["seq_len"].tolist() == [0, 1, 2, 0, 1, 0]


def test_split_neural_seals_2026_and_super_overs() -> None:
    rows = []
    for season in (2022, 2023, 2024, 2025, 2026):
        rows.append({"season_start_year": season, "match_id": f"m{season}"})
    rows.append({"season_start_year": 2025, "match_id": "m2025", "is_super_over": True})
    inner_train, inner_val, full_train, validation = split_neural(_frame(rows))
    assert sorted(inner_train["season_start_year"].to_list()) == [2022, 2023]
    assert inner_val["season_start_year"].to_list() == [2024]
    assert sorted(full_train["season_start_year"].to_list()) == [2022, 2023, 2024]
    assert validation["season_start_year"].to_list() == [2025]
    for frame in (inner_train, inner_val, full_train, validation):
        assert 2026 not in frame["season_start_year"].to_list()
        assert not frame["is_super_over"].any()


def test_vocab_unknown_mapping() -> None:
    vocab = build_vocab(["bat2", "bat1", "bat2"])
    assert vocab == {"bat1": 1, "bat2": 2}
    encoded = encode_ids(["bat1", "debutant", "bat2"], vocab)
    assert encoded.tolist() == [1, 0, 2]


def test_temperature_scaling_sanity() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, len(OUTCOME_CLASSES), size=4000)
    # Overconfident logits: true class gets +6, so T > 1 should help.
    logits = rng.normal(0, 0.1, size=(4000, len(OUTCOME_CLASSES)))
    logits[np.arange(4000), y] += 6.0
    # Flip 20% of labels so the model is genuinely overconfident.
    flip = rng.random(4000) < 0.2
    y_observed = np.where(flip, rng.integers(0, len(OUTCOME_CLASSES), size=4000), y)
    temperature = fit_temperature(logits, y_observed)
    assert temperature > 1.0

    def nll(probs: np.ndarray) -> float:
        picked = np.clip(probs[np.arange(4000), y_observed], 1e-15, 1.0)
        return float(-np.mean(np.log(picked)))

    assert nll(apply_temperature(logits, temperature)) < nll(softmax(logits))
    probs = apply_temperature(logits, temperature)
    assert np.allclose(probs.sum(axis=1), 1.0)
    with pytest.raises(ValueError, match="positive"):
        apply_temperature(logits, 0.0)


def _tiny_data(n_rows: int = 256, tabular_dim: int = 20, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "tabular": rng.normal(size=(n_rows, tabular_dim)).astype(np.float32),
        "ids": {column: rng.integers(0, 6, size=n_rows) for column, _ in ENTITY_COLUMNS},
        "seq_outcome": rng.integers(0, len(OUTCOME_CLASSES) + 1, size=(n_rows, 12)),
        "seq_numeric": rng.normal(size=(n_rows, 12, 8)).astype(np.float32),
        "seq_len": rng.integers(0, 13, size=n_rows),
        "y": rng.integers(0, len(OUTCOME_CLASSES), size=n_rows),
    }


def test_model_output_shape_and_probabilities() -> None:
    pytest.importorskip("torch")
    from cricket_predictor.models.neural import (
        NEURAL_CONFIG,
        _build_model,
        _class_prior_logits,
        _predict_logits,
    )

    data = _tiny_data()
    vocab_sizes = {column: 5 for column, _ in ENTITY_COLUMNS}
    for variant in ("full", "no_gru"):
        model = _build_model(
            20, vocab_sizes, variant, NEURAL_CONFIG, _class_prior_logits(data["y"])
        )
        logits = _predict_logits(model, data)
        assert logits.shape == (len(data["y"]), len(OUTCOME_CLASSES))
        probs = softmax(logits)
        assert np.allclose(probs.sum(axis=1), 1.0)
        assert (probs > 0).all()


def test_training_smoke_early_stopping() -> None:
    pytest.importorskip("torch")
    from cricket_predictor.models.neural import NEURAL_CONFIG, _train_one

    config = {**NEURAL_CONFIG, "batch_size": 64}
    vocab_sizes = {column: 5 for column, _ in ENTITY_COLUMNS}
    result = _train_one(
        seed=42,
        variant="full",
        train_data=_tiny_data(256, seed=1),
        validation_data=_tiny_data(128, seed=2),
        tabular_dim=20,
        vocab_sizes=vocab_sizes,
        config=config,
        max_epochs=3,
        patience=2,
        label="test",
    )
    assert 1 <= result["best_epoch"] <= 3
    assert result["validation_logits"].shape == (128, len(OUTCOME_CLASSES))
    assert np.isfinite(result["validation_log_loss"])


def test_missing_torch_error_is_clear(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    from cricket_predictor.models.neural import _require_torch

    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("No module named 'torch'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    with pytest.raises(RuntimeError, match="neural"):
        _require_torch()
