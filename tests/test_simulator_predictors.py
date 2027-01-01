"""Simulator predictor + feature-assembler tests (Milestone 5)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from cricket_predictor.features.build import FEATURE_COLUMNS
from cricket_predictor.models.train import MODEL_FEATURE_COLUMNS, OneHotFeatureEncoder
from cricket_predictor.simulator.engine import InitialState, InningsContext, SimulationState
from cricket_predictor.simulator.predictors import (
    FeatureAssembler,
    LogisticPredictor,
    NeuralEnsemblePredictor,
    PhaseBaselinePredictor,
)
from cricket_predictor.simulator.snapshots import (
    BATTER_SNAPSHOT_COLUMNS,
    BOWLER_SNAPSHOT_COLUMNS,
    MATCHUP_SNAPSHOT_COLUMNS,
    SNAPSHOT_COLUMNS,
    VENUE_TEAM_SNAPSHOT_COLUMNS,
    SnapshotBundle,
)


def make_bundle(order: tuple[str, ...], pool: tuple[str, ...]) -> SnapshotBundle:
    bundle = SnapshotBundle()
    for player_id in order:
        bundle.batter[player_id] = {c: 1.25 for c in BATTER_SNAPSHOT_COLUMNS}
    for player_id in pool:
        bundle.bowler[player_id] = {c: 0.75 for c in BOWLER_SNAPSHOT_COLUMNS}
    for batter_id in order:
        for bowler_id in pool:
            bundle.matchup[(batter_id, bowler_id)] = {c: 0.5 for c in MATCHUP_SNAPSHOT_COLUMNS}
    bundle.venue_team = {c: 2.0 for c in VENUE_TEAM_SNAPSHOT_COLUMNS}
    return bundle


def make_context() -> InningsContext:
    order = tuple(f"bat{i}" for i in range(11))
    pool = tuple(f"bowl{i}" for i in range(5))
    return InningsContext(
        batting_team="A",
        bowling_team="B",
        batting_order=order,
        bowling_pool=pool,
        venue_id="venue1",
        season_start_year=2025,
        rules_version="2024",
        toss_decision="bat",
        batting_team_won_toss=True,
        innings_number=2,
        target_runs=180,
        snapshot=make_bundle(order, pool),
    )


def test_snapshot_columns_partition_features() -> None:
    groups = [
        set(BATTER_SNAPSHOT_COLUMNS),
        set(BOWLER_SNAPSHOT_COLUMNS),
        set(MATCHUP_SNAPSHOT_COLUMNS),
        set(VENUE_TEAM_SNAPSHOT_COLUMNS),
    ]
    # 67 pre-M14 + 34 experience/workload columns (17 per role).
    assert sum(len(group) for group in groups) == len(SNAPSHOT_COLUMNS) == 101
    assert set(SNAPSHOT_COLUMNS) <= set(FEATURE_COLUMNS)
    # Remaining-resource/venue/attribute/age columns are assembled
    # per state, never snapshot columns.
    assert not any(
        column.startswith(("rem_", "venue_altitude", "attr_", "age_"))
        for column in SNAPSHOT_COLUMNS
    )
    assert sum(c.startswith("exp_batter_") for c in BATTER_SNAPSHOT_COLUMNS) == 17
    assert sum(c.startswith("exp_bowler_") for c in BOWLER_SNAPSHOT_COLUMNS) == 17


def test_assembler_hand_built_state() -> None:
    context = make_context()
    initial = InitialState(
        score=120,
        wickets=3,
        legal_balls=66,
        striker_pos=3,
        non_striker_pos=4,
        next_batter_pos=5,
        batter_figures={3: {"balls": 20, "runs": 30, "fours": 3, "sixes": 1, "dots": 6}},
        bowler_figures={"bowl0": {"attempts": 13, "legal": 12, "conceded": 20, "wickets": 1}},
        partnership_runs=45,
        partnership_balls=30,
        batter_recent={3: [(1, 0, 0), (4, 1, 0), (0, 0, 1)]},
    )
    state = SimulationState([context], [1], [initial])
    state.ensure_bowler(np.array([0]))
    assembler = FeatureAssembler()
    assembler.prepare([context])
    features = assembler.assemble(state, np.array([0]))
    assert set(FEATURE_COLUMNS) <= set(features)
    assert features["score_before"][0] == 120
    assert features["wickets_before"][0] == 3
    assert features["over_number"][0] == 12
    assert features["ball_in_over"][0] == 1
    assert features["phase"][0] == "middle"
    assert features["is_chase"][0]
    assert features["runs_required"][0] == 60
    assert features["required_run_rate"][0] == pytest.approx(60 / 54 * 6)
    assert features["current_run_rate"][0] == pytest.approx(120 / 66 * 6)
    assert features["batter_batting_position"][0] == 4
    assert features["batter_runs_innings"][0] == 30
    assert features["batter_prev6_runs"][0] == 5
    assert features["batter_prev6_boundaries"][0] == 1
    assert features["partnership_runs"][0] == 45
    # Snapshot columns come from the bundle, fixed during the match.
    assert features[BATTER_SNAPSHOT_COLUMNS[0]][0] == 1.25
    assert features[BOWLER_SNAPSHOT_COLUMNS[0]][0] == 0.75
    assert features[MATCHUP_SNAPSHOT_COLUMNS[0]][0] == 0.5
    assert features[VENUE_TEAM_SNAPSHOT_COLUMNS[0]][0] == 2.0
    assert features["striker_id"][0] == "bat3"


def test_assembler_encoded_matches_encoder_transform() -> None:
    context = make_context()
    assembler = FeatureAssembler()
    assembler.prepare([context])
    state = SimulationState([context], [4])
    state.ensure_bowler(np.arange(4))
    features = assembler.assemble(state, np.arange(4))
    frame = pl.DataFrame(
        {column: features[column] for column in MODEL_FEATURE_COLUMNS},
        schema_overrides={
            column: pl.String
            for column in (
                "rules_version",
                "phase",
                "batting_team",
                "bowling_team",
                "toss_decision",
            )
        },
    )
    encoder = OneHotFeatureEncoder(MODEL_FEATURE_COLUMNS, min_frequency=1).fit(frame)
    expected = encoder.transform(frame)
    actual = assembler.assemble_encoded(state, np.arange(4), encoder)
    assert actual.shape == expected.shape
    assert np.allclose(actual, expected)


def test_phase_predictor_probabilities() -> None:
    distribution = np.full(10, 0.1)
    predictor = PhaseBaselinePredictor(
        {"powerplay": distribution, "middle": distribution, "death": distribution},
        distribution,
    )
    state = SimulationState([make_context()], [3])
    probabilities = predictor.predict(state, np.arange(3))
    assert probabilities.shape == (3, 10)
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_logistic_predictor_with_stub_classifier() -> None:
    context = make_context()
    assembler = FeatureAssembler()
    assembler.prepare([context])
    state = SimulationState([context], [2])
    state.ensure_bowler(np.arange(2))
    features = assembler.assemble(state, np.arange(2))
    frame = pl.DataFrame(
        {column: features[column] for column in MODEL_FEATURE_COLUMNS},
        schema_overrides={
            column: pl.String
            for column in (
                "rules_version",
                "phase",
                "batting_team",
                "bowling_team",
                "toss_decision",
            )
        },
    )
    encoder = OneHotFeatureEncoder(MODEL_FEATURE_COLUMNS, min_frequency=1).fit(frame)

    class StubClassifier:
        classes_ = np.arange(10)

        def predict_proba(self, matrix):
            return np.full((len(matrix), 10), 0.1)

    class StubModel:
        pass

    model = StubModel()
    model.encoder = encoder
    model.classifier = StubClassifier()
    predictor = LogisticPredictor(model)
    predictor.prepare([context])
    probabilities = predictor.predict(state, np.arange(2))
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_neural_predictor_tiny_model() -> None:
    torch = pytest.importorskip("torch")
    from cricket_predictor.models.neural import (
        ENTITY_COLUMNS,
        NEURAL_CONFIG,
        _build_model,
        build_vocab,
    )

    context = make_context()
    assembler = FeatureAssembler()
    assembler.prepare([context])
    state = SimulationState([context], [2])
    state.ensure_bowler(np.arange(2))
    features = assembler.assemble(state, np.arange(2))
    frame = pl.DataFrame(
        {column: features[column] for column in MODEL_FEATURE_COLUMNS},
        schema_overrides={
            column: pl.String
            for column in (
                "rules_version",
                "phase",
                "batting_team",
                "bowling_team",
                "toss_decision",
            )
        },
    )
    encoder = OneHotFeatureEncoder(MODEL_FEATURE_COLUMNS, min_frequency=1).fit(frame)
    vocabs = {
        "striker_id": build_vocab(list(context.batting_order)),
        "bowler_id": build_vocab(list(context.bowling_pool)),
        "venue_id": build_vocab([context.venue_id]),
        "batting_team": build_vocab([context.batting_team]),
        "bowling_team": build_vocab([context.bowling_team]),
        "competition": build_vocab([context.competition]),
    }
    model = _build_model(
        len(encoder.feature_names_),
        {column: len(vocabs[column]) for column, _ in ENTITY_COLUMNS},
        "full",
        NEURAL_CONFIG,
        np.zeros(10),
    )
    model.eval()
    predictor = NeuralEnsemblePredictor([model], [1.0], encoder, vocabs)
    predictor.prepare([context])
    probabilities = predictor.predict(state, np.arange(2))
    assert probabilities.shape == (2, 10)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert torch is not None


def test_snapshot_provider_as_of_excludes_same_date() -> None:
    from datetime import date

    from cricket_predictor.simulator.snapshots import snapshot_provider_as_of

    matches = pl.DataFrame(
        {
            "match_id": ["m1", "m2"],
            "match_date": [date(2024, 4, 1), date(2024, 4, 3)],
            "season": ["2024", "2024"],
            "venue_id": ["v1", "v1"],
        }
    )
    delivery = {
        "match_id": "m1",
        "innings_index": 1,
        "delivery_index_in_innings": 0,
        "innings_team": "A",
        "bowling_team": "B",
        "is_super_over": False,
        "striker_id": "bat0",
        "non_striker_id": "bat1",
        "bowler_id": "bowl0",
        "runs_batter": 4,
        "runs_total": 4,
        "extras_byes": 0,
        "extras_leg_byes": 0,
        "extras_penalty": 0,
        "is_wide": False,
        "is_no_ball": False,
        "is_legal_delivery": True,
        "dismissal_kinds": [],
        "players_out_ids": [],
    }
    deliveries = pl.DataFrame([delivery])
    provider = snapshot_provider_as_of(matches, deliveries, date(2024, 4, 3))
    bundle = provider.bundle_for(["bat0"], ["bowl0"], "v1", "A", "B")
    assert bundle.batter["bat0"]["batter_career_balls_faced"] == 1
    assert bundle.batter["bat0"]["batter_days_since_prev_match"] == 2
    same_day = snapshot_provider_as_of(matches, deliveries, date(2024, 4, 1))
    bundle_same_day = same_day.bundle_for(["bat0"], ["bowl0"], "v1", "A", "B")
    assert bundle_same_day.batter["bat0"]["batter_career_balls_faced"] == 0
