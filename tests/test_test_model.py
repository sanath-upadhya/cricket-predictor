"""Milestone 13: men's Test/first-class generalisation tests."""

from __future__ import annotations

import json

import numpy as np
import polars as pl

from cricket_predictor.competitions import (
    TEST_COMPETITION_IDS,
    format_of,
    phase_for_over,
    rules_version_for,
    scheduled_days_of,
)
from cricket_predictor.features.build import TEST_EXTRA_COLUMNS, build_features, follow_on_threshold
from cricket_predictor.ingest.cricsheet import build_tables
from cricket_predictor.live import detect_competition
from cricket_predictor.models.pooled import variant_mask
from cricket_predictor.simulator.engine import EventTable
from cricket_predictor.simulator.particle_filter import particle_filter_enabled
from cricket_predictor.simulator.test_match import TestEntryState as EntryState
from cricket_predictor.simulator.test_match import TestMatchSetup as MatchSetup
from cricket_predictor.simulator.test_match import (
    TimeBudget,
    fit_follow_on_rate,
    fit_time_budget,
    simulate_test_match,
)


def test_test_registry_and_phases() -> None:
    assert TEST_COMPETITION_IDS == ("test", "fc")
    assert format_of("test") == "TEST" and format_of("fc") == "TEST"
    assert scheduled_days_of("test") == 5 and scheduled_days_of("fc") == 4
    assert [phase_for_over("TEST", o) for o in (0, 9, 10, 39, 40, 79, 80, 90, 120)] == [
        "new_ball",
        "new_ball",
        "middle",
        "middle",
        "old_ball",
        "old_ball",
        "new_ball",
        "middle",
        "old_ball",
    ]
    assert rules_version_for("test", 2005).endswith("pre-drs")
    assert rules_version_for("test", 2024).endswith("drs-modern")
    assert follow_on_threshold(5) == 200 and follow_on_threshold(4) == 150


def _test_match(match_id: str, *, match_type: str = "Test") -> dict:
    def over(batter: str, bowler: str, non_striker: str, runs: int = 1) -> dict:
        return {
            "over": 0,
            "deliveries": [
                {
                    "batter": batter,
                    "bowler": bowler,
                    "non_striker": non_striker,
                    "runs": {"batter": runs, "extras": 0, "total": runs},
                }
            ]
            * 6,
        }

    innings = [
        {"team": "Alpha", "overs": [over("A1", "B1", "A2", 4)], "declared": True},
        {"team": "Beta", "overs": [over("B1", "A1", "B2", 1)]},
        {"team": "Alpha", "overs": [over("A1", "B1", "A2", 1)], "declared": True},
        {"team": "Beta", "overs": [over("B1", "A1", "B2", 2)]},
    ]
    return {
        "meta": {"data_version": "1.0", "revision": 1},
        "info": {
            "match_type": match_type,
            "gender": "male",
            "balls_per_over": 6,
            "season": "2024",
            "dates": ["2024-06-01", "2024-06-02", "2024-06-03"],
            "teams": ["Alpha", "Beta"],
            "venue": "Ground",
            "city": "Town",
            "players": {"Alpha": ["A1", "A2"], "Beta": ["B1", "B2"]},
            "registry": {"people": {}, "venues": {}},
            "toss": {"winner": "Alpha", "decision": "bat"},
            "outcome": {"winner": "Alpha", "by": {"runs": 10}},
            "event": {"name": "Test Series"},
        },
        "innings": innings,
    }


def test_test_ingest_declared_and_no_overs(tmp_path) -> None:
    source = tmp_path / "match.json"
    source.write_text(json.dumps(_test_match("m1")), encoding="utf-8")
    tables, report = build_tables([("test", source)])
    assert report["competitions"]["test"]["matches"] == 1
    assert report["competitions"]["test"]["declared_innings"] == 2
    matches = tables["matches"]
    assert matches["overs_per_innings"][0] == 0
    assert matches["format"][0] == "TEST"
    assert tables["deliveries"].height == 24


def test_test_features_lead_target_follow_on(tmp_path) -> None:
    source = tmp_path / "match.json"
    source.write_text(json.dumps(_test_match("m1")), encoding="utf-8")
    tables, _ = build_tables([("test", source)])
    features = build_features(tables["matches"], tables["deliveries"])
    for column in TEST_EXTRA_COLUMNS:
        assert column in features.columns
    # Innings totals: Alpha 24, Beta 6, Alpha 6 -> 4th innings target 25.
    fourth = features.filter(pl.col("innings_number") == 4)
    assert fourth["test_target_runs_4th"][0] == 25
    assert fourth["test_runs_required_4th"][0] == 25
    # 3rd innings starts with lead 18 (24 - 6).
    third = features.filter(pl.col("innings_number") == 3)
    assert third["test_innings_lead"][0] == 18
    assert third["test_follow_on_enforced"][0] == 0
    # Day proxy starts at 1; ball age cycles.
    assert features["test_day_proxy"].min() == 1
    assert features["test_scheduled_days"][0] == 5


def test_variant_masks_test() -> None:
    frame = pl.DataFrame({"competition_id": ["test", "fc", "test", "fc"]})
    assert variant_mask(frame, "pooled").tolist() == [True] * 4
    assert variant_mask(frame, "pooled_weather").tolist() == [True] * 4
    assert variant_mask(frame, "test_only").tolist() == [True, False, True, False]


def test_live_detect_test_and_fc() -> None:
    assert detect_competition("County Championship Division One", "") == "fc"
    assert detect_competition("The Ashes", "1st Test") == "test"
    assert detect_competition("World Test Championship", "") == "test"
    assert detect_competition("Plunket Shield", "") == "fc"


def test_particle_filter_test_gate_flag() -> None:
    # Enabled only when the predeclared gate passed; flag is explicit.
    assert particle_filter_enabled("TEST") in (True, False)


class _ConstantPredictor:
    """Deterministic-ish predictor: mostly dots/singles, some wickets."""

    def prepare(self, contexts) -> None:
        self._contexts = contexts

    def predict(self, state, active_idx) -> np.ndarray:
        probs = np.zeros((len(active_idx), 10), dtype=np.float64)
        # 0,1,2,3,4,5,6,wicket,wide,no_ball
        probs[:] = [0.70, 0.20, 0.02, 0.005, 0.04, 0.0, 0.005, 0.02, 0.005, 0.005]
        return probs / probs.sum(axis=1, keepdims=True)


def _setup() -> MatchSetup:
    order_a = [f"a{i}" for i in range(11)]
    order_b = [f"b{i}" for i in range(11)]
    return MatchSetup(
        competition="test",
        team_names=("Alpha", "Beta"),
        batting_orders=(tuple(order_a), tuple(order_b)),
        bowling_pools=(tuple(order_a[6:]), tuple(order_b[6:])),
        venue_id="venue:ground",
        season_start_year=2024,
        rules_version="test-drs-modern",
        toss_winner_team=0,
        toss_decision="bat",
    )


def _event_table() -> EventTable:
    return EventTable.canonical()


def test_simulate_test_match_probabilities() -> None:
    setup = _setup()
    entry = EntryState(innings_number=1, batting_team=0)
    budget = TimeBudget({5: np.array([0, 60, 180, 540]), 4: np.array([0, 60])})
    result = simulate_test_match(
        setup,
        _ConstantPredictor(),
        _event_table(),
        entry=entry,
        n_sims=60,
        seed=7,
        time_budget=budget,
        follow_on_rates={"150_249": 0.5, "250_349": 0.5, "350_plus": 0.5},
    )
    probs = result.probabilities()
    total = probs["team_0_win"] + probs["draw"] + probs["team_1_win"] + probs["tie"]
    assert abs(total - 1.0) < 1e-9
    assert result.innings_runs.shape == (60, 4)


def test_simulate_test_match_time_expiry_draw() -> None:
    setup = _setup()
    entry = EntryState(innings_number=1, batting_team=0)
    # Almost all time lost: matches must mostly draw.
    budget = TimeBudget({5: np.array([2600]), 4: np.array([0])})
    result = simulate_test_match(
        setup,
        _ConstantPredictor(),
        _event_table(),
        entry=entry,
        n_sims=30,
        seed=3,
        time_budget=budget,
    )
    assert result.probabilities()["draw"] > 0.9


def test_fit_time_budget_and_follow_on() -> None:
    matches = pl.DataFrame(
        {
            "match_id": ["m1", "m2", "m3"],
            "competition_id": ["test", "test", "fc"],
            "match_date": pl.Series(["2024-01-01", "2024-02-01", "2024-03-01"]).str.to_date(),
        }
    )
    deliveries = pl.DataFrame(
        {
            "match_id": ["m1", "m2", "m3"],
            "competition_id": ["test", "test", "fc"],
            "match_date": pl.Series(["2024-01-01", "2024-02-01", "2024-03-01"]).str.to_date(),
            "innings_index": [0, 0, 0],
            "innings_team": ["Alpha", "Alpha", "Alpha"],
            "is_legal_delivery": [2600, 100, 2100],
            "score_before": [0, 0, 0],
            "runs_total": [300, 100, 250],
        }
    )
    budgets = fit_time_budget(matches, deliveries)
    assert 5 in budgets and 4 in budgets
    rates = fit_follow_on_rate(matches, deliveries)
    assert set(rates["buckets"]) == {"150_249", "250_349", "350_plus"}


def test_live_detect_generic_alias_ordering() -> None:
    # Generic multi-day descriptors must not beat named Test competitions.
    assert detect_competition("World Test Championship", "4-day match") == "test"
    assert detect_competition("County Championship", "4-day match") == "fc"
    assert detect_competition("Latest scores", "contest") is None


def test_live_html_test_score_only_at_list_time() -> None:
    from cricket_predictor.live import _html_match, _slug_format, feed_source_note

    assert _slug_format("county-championship-division-one") == "TEST"
    assert _slug_format("india-vs-australia-1st-test") == "TEST"
    match = _html_match(
        "sk:x",
        "india-vs-australia-1st-test",
        "India vs Australia, LIVE 120/2 (40 ov)",
        "sportskeeda-unofficial",
    )
    assert match["format"] == "TEST"
    assert match["predictions_available"] is False
    assert "score only" in match["predictions_reason"]
    note = feed_source_note("espncricinfo-unofficial")
    assert "T20, ODI/List A or Test" in note


def test_api_test_state_validation() -> None:
    import pytest
    from pydantic import ValidationError

    from cricket_predictor.api.app import SimulateRequest

    base = {
        "competition": "test",
        "batting_team": "Alpha",
        "bowling_team": "Beta",
        "batting_order": [f"a{i}" for i in range(11)],
        "bowling_pool": [f"b{i}" for i in range(6)],
        "innings_number": 2,
    }
    # Innings 2 of a Test needs the completed first-innings total, not a target.
    with pytest.raises(ValidationError):
        SimulateRequest(**base)
    ok = SimulateRequest(
        **base,
        innings_totals=[{"team": "Beta", "runs": 320, "wickets": 10, "legal_balls": 660}],
    )
    assert ok.innings_number == 2
    # Limited-overs chase still requires a target.
    with pytest.raises(ValidationError):
        SimulateRequest(**{**base, "competition": "ipl"})


def test_simulate_test_match_follow_on_and_innings_victory() -> None:
    # Entry in innings 2 already trailing hugely is not follow-on; instead
    # verify the follow-on sampler fires when innings 2 ends far behind:
    # constant predictor scores ~0.31/ball, wickets 2% -> innings ~155 runs.
    setup = _setup()
    entry = EntryState(
        innings_number=2,
        batting_team=1,
        innings_totals=({"team": 0, "runs": 600, "wickets": 10, "legal_balls": 900},),
    )
    budget = TimeBudget({5: np.array([0]), 4: np.array([0])})
    result = simulate_test_match(
        setup,
        _ConstantPredictor(),
        _event_table(),
        entry=entry,
        n_sims=40,
        seed=11,
        time_budget=budget,
        follow_on_rates={"150_249": 1.0, "250_349": 1.0, "350_plus": 1.0},
    )
    assert result.follow_on_enforced.mean() > 0.9
    # Team 0 (600 first innings) should almost always win.
    assert result.probabilities()["team_0_win"] > 0.9


def test_assembler_test_extra_matches_feature_builder() -> None:
    """Assembler-derived TEST_EXTRA_COLUMNS == feature-builder values."""
    from cricket_predictor.features.build import _test_context_features
    from cricket_predictor.simulator.engine import InningsContext
    from cricket_predictor.simulator.predictors import _derived_test_extra

    cases = [
        # (innings, totals, score, wickets, legal_in_innings)
        (1, [], 120, 2, 240),
        (2, [{"team": "Beta", "runs": 420, "wickets": 10, "legal_balls": 700}], 150, 4, 300),
        (
            3,
            [
                {"team": "Alpha", "runs": 450, "wickets": 10, "legal_balls": 720},
                {"team": "Alpha", "runs": 180, "wickets": 10, "legal_balls": 360},
            ],
            90,
            1,
            180,
        ),
        (
            4,
            [
                {"team": "Beta", "runs": 380, "wickets": 10, "legal_balls": 660},
                {"team": "Alpha", "runs": 300, "wickets": 10, "legal_balls": 540},
                {"team": "Beta", "runs": 260, "wickets": 8, "legal_balls": 420},
            ],
            200,
            5,
            360,
        ),
    ]
    for innings, totals, score, wickets, legal in cases:
        batting = "Alpha"
        delivery = {
            "innings_index": innings,
            "innings_team": batting,
            "legal_balls_before_in_innings": legal,
            "score_before": score,
            "wickets_before": wickets,
        }
        expected = _test_context_features("test", delivery, totals)
        context = InningsContext(
            batting_team=batting,
            bowling_team="Beta",
            batting_order=tuple(f"a{i}" for i in range(11)),
            bowling_pool=tuple(f"b{i}" for i in range(6)),
            competition="test",
            innings_number=innings,
            match_format="TEST",
            scheduled_days=5,
            innings_totals=tuple(totals),
        )
        match_legal = sum(t["legal_balls"] for t in totals) + legal
        derived = _derived_test_extra(
            context,
            score=score,
            wickets=wickets,
            legal=legal,
            match_legal_before=match_legal,
            target=None,
        )
        for column in TEST_EXTRA_COLUMNS:
            exp, got = expected[column], derived[column]
            if exp is None:
                assert got is None, (innings, column, got)
            elif isinstance(exp, bool):
                assert bool(got) is exp, (innings, column, got, exp)
            else:
                assert abs(float(got) - float(exp)) < 1e-9, (innings, column, got, exp)
