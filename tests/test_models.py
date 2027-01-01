"""Milestone 3 model/evaluation tests: synthetic, no network, fast."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from cricket_predictor.evaluation.metrics import (
    OUTCOME_CLASSES,
    align_probabilities,
    bootstrap_log_loss_diff,
    brier_binary,
    calibration_by_class,
    encode_outcomes,
    expected_runs_rmse,
    log_loss,
)
from cricket_predictor.features import FEATURE_COLUMNS
from cricket_predictor.models.train import (
    FEATURE_GROUPS,
    MODEL_FEATURE_COLUMNS,
    SHIPPED_FEATURE_COLUMNS,
    GlobalDistribution,
    LightGBMModel,
    LogisticModel,
    OneHotFeatureEncoder,
    PhaseDistribution,
    columns_for_groups,
    split_train_validation,
)


def _frame(rows: list[dict]) -> pl.DataFrame:
    base = {
        "season_start_year": 2024,
        "is_super_over": False,
        "phase": "powerplay",
        "label_outcome_class": "1",
        "label_runs_total": 1,
        "match_id": "m1",
    }
    return pl.DataFrame([{**base, **row} for row in rows])


def test_split_is_chronological_and_seals_2026() -> None:
    df = _frame(
        [
            {"season_start_year": 2023},
            {"season_start_year": 2024},
            {"season_start_year": 2025},
            {"season_start_year": 2026},
            {"season_start_year": 2025, "is_super_over": True},
            {"season_start_year": 2024, "is_super_over": True},
        ]
    )
    train, validation = split_train_validation(df)
    assert sorted(train["season_start_year"].to_list()) == [2023, 2024]
    assert validation["season_start_year"].to_list() == [2025]
    for split in (train, validation):
        assert split["season_start_year"].max() <= 2025
        assert not split["is_super_over"].any()


def test_feature_groups_partition_all_features() -> None:
    grouped = [c for columns in FEATURE_GROUPS.values() for c in columns]
    assert sorted(grouped) == sorted(FEATURE_COLUMNS)
    assert len(grouped) == len(set(grouped)) == 227  # 152 + 75 M14
    assert FEATURE_GROUPS["excluded"][0] == "is_super_over"
    assert len(FEATURE_GROUPS["excluded"]) == 17  # + 16 Test extras (M13)
    shipped = columns_for_groups(("state", "career", "form", "matchup", "venue_team"))
    assert shipped == SHIPPED_FEATURE_COLUMNS
    assert len(shipped) == 135
    assert len(MODEL_FEATURE_COLUMNS) == 210
    # M14 families are separately selectable for ablation.
    assert len(FEATURE_GROUPS["remaining_bat"]) == 10
    assert len(FEATURE_GROUPS["remaining_bowl"]) == 10
    assert len(FEATURE_GROUPS["experience"]) == 34
    assert len(FEATURE_GROUPS["venue_physics"]) == 4
    assert len(FEATURE_GROUPS["attributes"]) == 8
    assert len(FEATURE_GROUPS["age"]) == 9


def test_global_distribution_smoothing() -> None:
    y = encode_outcomes(["0", "0", "1", "wicket"])
    model = GlobalDistribution(alpha=1.0).fit(y)
    proba = model.predict_proba(3)
    assert proba.shape == (3, len(OUTCOME_CLASSES))
    assert proba.sum(axis=1) == pytest.approx(np.ones(3))
    # Counts 2/1/1 plus alpha=1 over 4+10 smoothed total.
    assert proba[0, OUTCOME_CLASSES.index("0")] == pytest.approx(3 / 14)
    assert proba[0, OUTCOME_CLASSES.index("6")] == pytest.approx(1 / 14)


def test_phase_distribution_fallback_for_unseen_phase() -> None:
    phases = ["powerplay"] * 4 + ["death"] * 4
    y = encode_outcomes(["4", "4", "6", "0", "wicket", "0", "1", "wide"])
    model = PhaseDistribution(alpha=1.0).fit(phases, y)
    proba = model.predict_proba(["powerplay", "death", "middle"])
    assert proba.sum(axis=1) == pytest.approx(np.ones(3))
    # Unseen "middle" falls back to the global distribution.
    global_proba = GlobalDistribution(alpha=1.0).fit(y).predict_proba(1)[0]
    assert proba[2] == pytest.approx(global_proba)
    assert proba[0, OUTCOME_CLASSES.index("4")] > proba[1, OUTCOME_CLASSES.index("4")]


def test_metric_correctness_on_known_probabilities() -> None:
    y = encode_outcomes(["0", "wicket"])
    proba = np.zeros((2, len(OUTCOME_CLASSES)))
    proba[0, OUTCOME_CLASSES.index("0")] = 0.5
    proba[0, OUTCOME_CLASSES.index("1")] = 0.5
    proba[1, OUTCOME_CLASSES.index("wicket")] = 0.25
    proba[1, OUTCOME_CLASSES.index("0")] = 0.75
    assert log_loss(y, proba) == pytest.approx(-(np.log(0.5) + np.log(0.25)) / 2)
    assert brier_binary(np.array([0.0, 1.0]), np.array([0.25, 0.75])) == pytest.approx(0.0625)

    calibration = {row["outcome"]: row for row in calibration_by_class(y, proba)}
    assert calibration["0"]["predicted_mean"] == pytest.approx(0.625)
    assert calibration["0"]["observed_rate"] == pytest.approx(0.5)
    assert calibration["wicket"]["abs_error"] == pytest.approx(0.375)

    conditional_means = np.zeros(len(OUTCOME_CLASSES))
    conditional_means[OUTCOME_CLASSES.index("1")] = 1.0
    conditional_means[OUTCOME_CLASSES.index("wicket")] = 0.0
    # Expected runs: row0 = 0.5, row1 = 0.0; actual 1 and 0.
    rmse = expected_runs_rmse(proba, np.array([1.0, 0.0]), conditional_means)
    assert rmse == pytest.approx(np.sqrt(0.125))


def test_align_probabilities_reorders_and_fills_missing() -> None:
    proba = np.array([[0.2, 0.8], [0.6, 0.4]])
    aligned = align_probabilities(proba, ["wicket", "0"])
    assert aligned.shape == (2, len(OUTCOME_CLASSES))
    assert aligned.sum(axis=1) == pytest.approx(np.ones(2))
    assert aligned[0, OUTCOME_CLASSES.index("0")] == pytest.approx(0.8)
    assert aligned[0, OUTCOME_CLASSES.index("wicket")] == pytest.approx(0.2)
    assert aligned[0, OUTCOME_CLASSES.index("6")] == 0.0


def test_encode_outcomes_rejects_unknown() -> None:
    with pytest.raises(ValueError, match="Unknown outcome"):
        encode_outcomes(["7"])


def test_bootstrap_diff_sign_and_determinism() -> None:
    y = encode_outcomes(["0", "1", "wicket", "4"] * 5)
    perfect = np.full((len(y), len(OUTCOME_CLASSES)), 0.01 / 9)
    perfect[np.arange(len(y)), y] = 0.99
    uniform = np.full((len(y), len(OUTCOME_CLASSES)), 0.1)
    matches = np.array([f"m{i // 4}" for i in range(len(y))])
    result = bootstrap_log_loss_diff(y, perfect, uniform, matches, n_resamples=200)
    assert result["mean_diff"] < 0
    assert result["ci_95_high"] < 0
    assert result["prob_diff_below_zero"] == 1.0
    again = bootstrap_log_loss_diff(y, perfect, uniform, matches, n_resamples=200)
    assert result == again


def _synthetic_feature_frame(n: int, phase: str = "powerplay", seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    outcomes = rng.choice(list(OUTCOME_CLASSES), size=n)
    return pl.DataFrame(
        {
            "season_start_year": rng.integers(2020, 2025, size=n),
            "is_super_over": [False] * n,
            "innings_number": rng.integers(1, 3, size=n),
            "phase": [phase] * n,
            "score_before": rng.integers(0, 180, size=n),
            "current_run_rate": rng.normal(8.0, 1.5, size=n),
            "label_outcome_class": outcomes,
            "label_runs_total": rng.integers(0, 7, size=n),
            "match_id": [f"m{i // 20}" for i in range(n)],
        }
    )


def test_one_hot_encoder_unseen_category_and_nulls() -> None:
    columns = ["score_before", "current_run_rate", "phase"]
    train = _synthetic_feature_frame(200)
    train = train.with_columns(
        pl.when(pl.int_range(pl.len()) % 10 == 0)
        .then(None)
        .otherwise(pl.col("current_run_rate"))
        .alias("current_run_rate")
    )
    encoder = OneHotFeatureEncoder(columns, min_frequency=10).fit(train)
    unseen = _synthetic_feature_frame(5, phase="super_phase", seed=1)
    matrix = encoder.transform(unseen)
    assert matrix.shape[0] == 5
    assert not np.isnan(matrix).any()
    # Unseen phase lands in the __other__ bucket (last one-hot column).
    assert matrix[:, -1] == pytest.approx(np.ones(5))


def test_logistic_and_lightgbm_probabilities_align() -> None:
    columns = ["season_start_year", "innings_number", "phase", "score_before", "current_run_rate"]
    train = _synthetic_feature_frame(600)
    y = encode_outcomes(train["label_outcome_class"].to_list())
    validation = _synthetic_feature_frame(40, phase="unseen_phase", seed=2)
    for model in (LogisticModel(columns), LightGBMModel(columns)):
        model.fit(train, y)
        proba = model.predict_proba(validation)
        assert proba.shape == (40, len(OUTCOME_CLASSES))
        assert proba.sum(axis=1) == pytest.approx(np.ones(40))
        assert (proba >= 0).all()
