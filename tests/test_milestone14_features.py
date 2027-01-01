"""Milestone 14 feature families: leakage, masking, fallback, parity.

Covers rem_* (remaining resources), exp_* (experience/workload),
venue physics, and attr_*/age_* unknown fallbacks. All fixtures are
pre-2026; 2026 is sealed and never loaded here.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from cricket_predictor.features.build import (
    M14_COLUMNS,
    REM_COLUMNS,
    batter_quality,
    bowler_quality,
    build_features,
    remaining_resource_features,
    xi_masked,
)
from cricket_predictor.features.reference import (
    age_features,
    attribute_features,
    venue_physics_features,
)
from cricket_predictor.simulator.engine import InitialState, InningsContext, SimulationState
from cricket_predictor.simulator.predictors import FeatureAssembler
from cricket_predictor.simulator.snapshots import (
    BATTER_SNAPSHOT_COLUMNS,
    BOWLER_SNAPSHOT_COLUMNS,
    MATCHUP_SNAPSHOT_COLUMNS,
    VENUE_TEAM_SNAPSHOT_COLUMNS,
    SnapshotBundle,
)

XI_A = [f"a{i}" for i in range(1, 13)]  # 12 listed: 12th must be ignored
XI_B = [f"b{i}" for i in range(1, 13)]


def _tables(specs: list[dict[str, Any]]) -> tuple[pl.DataFrame, pl.DataFrame]:
    match_rows, delivery_rows = [], []
    for spec in specs:
        match_rows.append(
            {
                "match_id": spec["match_id"],
                "match_date": spec["match_date"],
                "dates": spec.get("dates", [spec["match_date"]]),
                "season": "2025",
                "competition_id": "test-comp",
                "rules_version": "test-era",
                "venue_id": spec.get("venue_id", "venue-unknown-xyz"),
                "team_1": "Team A",
                "team_2": "Team B",
                "team_1_player_ids": spec.get("xi_a", XI_A),
                "team_2_player_ids": spec.get("xi_b", XI_B),
                "toss_winner": "Team A",
                "toss_decision": "bat",
                "overs_per_innings": 20,
                "balls_per_over": 6,
            }
        )
        state: dict[int, dict[str, int]] = {}
        for raw in spec["deliveries"]:
            delivery = {
                "innings_index": 1,
                "innings_team": "Team A",
                "bowling_team": "Team B",
                "is_super_over": False,
                "target_runs": None,
                "target_overs": None,
                "over_index": 0,
                "striker_id": "a1",
                "non_striker_id": "a2",
                "bowler_id": "b1",
                "runs_batter": 0,
                "runs_extras": 0,
                "extras_byes": 0,
                "extras_leg_byes": 0,
                "extras_penalty": 0,
                "is_wide": False,
                "is_no_ball": False,
                "wicket_count": 0,
                "dismissal_kinds": [],
                "players_out_ids": [],
                **raw,
            }
            delivery["runs_total"] = delivery["runs_batter"] + delivery["runs_extras"]
            delivery["is_legal_delivery"] = not (delivery["is_wide"] or delivery["is_no_ball"])
            st = state.setdefault(
                delivery["innings_index"], {"score": 0, "wickets": 0, "legal": 0, "index": 0}
            )
            st["index"] += 1
            delivery_rows.append(
                {
                    "delivery_id": f"{spec['match_id']}:{delivery['innings_index']}:{st['index']}",
                    "match_id": spec["match_id"],
                    "delivery_index_in_innings": st["index"],
                    "delivery_index_in_over": st["index"],
                    "legal_balls_before_in_innings": st["legal"],
                    "legal_balls_before_in_over": st["legal"] % 6,
                    "score_before": st["score"],
                    "wickets_before": st["wickets"],
                    **delivery,
                }
            )
            st["score"] += delivery["runs_total"]
            st["wickets"] += delivery["wicket_count"]
            st["legal"] += int(delivery["is_legal_delivery"])
    matches = pl.DataFrame(match_rows)
    deliveries = pl.DataFrame(
        delivery_rows, schema_overrides={"target_runs": pl.Int64, "target_overs": pl.Float64}
    )
    return matches, deliveries


def _match(match_id: str, match_date: date, deliveries: list[dict[str, Any]], **kw: Any):
    return {"match_id": match_id, "match_date": match_date, "deliveries": deliveries, **kw}


def _unmasked_id(prefix: str) -> str:
    for i in range(1000):
        candidate = f"{prefix}-{i}"
        if not xi_masked(candidate, "Team A", "bat") and not xi_masked(candidate, "Team B", "bowl"):
            return candidate
    raise AssertionError("no unmasked id")


BASE = date(2025, 4, 1)


def test_m14_future_match_invariance() -> None:
    early = [
        _match(_unmasked_id("m1"), BASE, [{"runs_batter": 4}, {"runs_batter": 1}]),
        _match(_unmasked_id("m2"), BASE + timedelta(days=3), [{"runs_batter": 6}]),
    ]
    baseline = build_features(*_tables(early))
    future = _match(
        _unmasked_id("m3"),
        BASE + timedelta(days=10),
        [{"runs_batter": 6, "striker_id": "a9", "bowler_id": "b9"}] * 12,
        xi_a=[f"z{i}" for i in range(11)],
    )
    with_future = build_features(*_tables([*early, future]))
    assert_frame_equal(with_future.head(baseline.height), baseline)


def test_m14_same_date_invariance() -> None:
    target = _match(_unmasked_id("same"), BASE, [{"runs_batter": 2}, {"runs_batter": 0}])
    baseline = build_features(*_tables([target]))
    same_day_other = _match(
        _unmasked_id("other"),
        BASE,
        [{"runs_batter": 6, "striker_id": "a9", "bowler_id": "b9"}] * 6,
        xi_a=[f"q{i}" for i in range(11)],
        xi_b=[f"r{i}" for i in range(11)],
    )
    combined = build_features(*_tables([same_day_other, target]))
    rows = combined.filter(pl.col("match_id") == target["match_id"])
    assert_frame_equal(rows.select(baseline.columns), baseline)


def test_rem_future_deliveries_invariance() -> None:
    match_id = _unmasked_id("fut")
    head = [{"runs_batter": 1}]
    variant_a = _match(match_id, BASE, [*head, {"runs_batter": 6}] * 1)
    variant_b = _match(
        match_id,
        BASE,
        [
            *head,
            {
                "runs_batter": 0,
                "wicket_count": 1,
                "dismissal_kinds": ["bowled"],
                "players_out_ids": ["a1"],
                "over_index": 1,
            },
            {"striker_id": "a11", "non_striker_id": "a2", "bowler_id": "b11", "runs_batter": 4},
        ],
    )
    row_a = build_features(*_tables([variant_a])).row(0, named=True)
    row_b = build_features(*_tables([variant_b])).row(0, named=True)
    for column in M14_COLUMNS:
        assert row_a[column] == row_b[column], column


def test_rem_twelfth_player_ignored() -> None:
    match_id = _unmasked_id("twelfth")
    base = _match(match_id, BASE, [{"runs_batter": 1}, {"runs_batter": 2}])
    changed = _match(
        match_id,
        BASE,
        [{"runs_batter": 1}, {"runs_batter": 2}],
        xi_a=[*XI_A[:11], "someone-else"],
        xi_b=[*XI_B[:11], "another-sub"],
    )
    frame_a = build_features(*_tables([base]))
    frame_b = build_features(*_tables([changed]))
    assert_frame_equal(frame_a.select(REM_COLUMNS), frame_b.select(REM_COLUMNS))
    # First ball: 9 yet-to-appear in XI order, all 9 slots available.
    assert frame_a["rem_bat_count"][0] == 9
    assert frame_a["rem_bat_xi_known"][0] == 1
    assert frame_a["rem_bowl_xi_known"][0] == 1


def test_xi_masking_deterministic_and_rate() -> None:
    assert xi_masked("m", "Team A", "bat") == xi_masked("m", "Team A", "bat")
    masked = sum(xi_masked(f"match-{i}", "Team A", "bat") for i in range(4000))
    assert 0.07 < masked / 4000 < 0.13


def test_masked_xi_uses_last_seen_only() -> None:
    masked_id = next(
        f"masked-{i}" for i in range(1000) if xi_masked(f"masked-{i}", "Team A", "bat")
    )
    prior = _match(_unmasked_id("prior"), BASE, [{"runs_batter": 1}])
    masked = _match(
        masked_id,
        BASE + timedelta(days=7),
        [{"runs_batter": 1}],
        xi_a=[f"new{i}" for i in range(11)],
    )
    frame = build_features(*_tables([prior, masked]))
    row = frame.filter(pl.col("match_id") == masked_id).row(0, named=True)
    assert row["rem_bat_xi_known"] == 0
    # Last-seen XI (a1..a11) supplies the tail: 9 remaining.
    assert row["rem_bat_count"] == 9


def test_experience_workload_point_in_time() -> None:
    # a1 faces 6 balls on day 0 (multi-day: ends day 2), 12 balls day 5.
    first = _match(
        _unmasked_id("exp1"),
        BASE,
        [{"runs_batter": 1}] * 6,
        dates=[BASE, BASE + timedelta(days=2)],
    )
    second = _match(_unmasked_id("exp2"), BASE + timedelta(days=5), [{"runs_batter": 2}] * 12)
    third = _match(_unmasked_id("exp3"), BASE + timedelta(days=40), [{"runs_batter": 0}])
    frame = build_features(*_tables([first, second, third]))
    rows = {r["match_id"]: r for r in frame.iter_rows(named=True)}
    debut = rows[first["match_id"]]
    assert debut["exp_batter_is_debut"] == 1
    assert debut["exp_batter_days_since_debut"] == 0
    assert debut["exp_batter_rest_days_prev_match_end"] is None
    assert debut["exp_batter_innings_prior"] == 0
    second_row = rows[second["match_id"]]
    assert second_row["exp_batter_is_debut"] == 0
    assert second_row["exp_batter_days_since_debut"] == 5
    # Rest anchored on match END (day 2), not start.
    assert second_row["exp_batter_rest_days_prev_match_end"] == 3
    assert second_row["exp_batter_innings_prior"] == 1
    assert second_row["exp_batter_balls_faced_prev_7d"] == 6
    assert second_row["exp_batter_matches_prev_7d"] == 1
    third_row = rows[third["match_id"]]
    assert third_row["exp_batter_balls_faced_prev_7d"] == 0
    assert third_row["exp_batter_balls_faced_prev_28d"] == 0
    assert third_row["exp_batter_balls_faced_prev_90d"] == 18
    assert third_row["exp_batter_matches_prev_90d"] == 2
    assert third_row["exp_bowler_legal_balls_prev_90d"] == 18  # b1 bowled every ball
    assert 0 <= third_row["exp_batter_acwr"] <= 4


def test_unknown_fallbacks() -> None:
    venue = venue_physics_features("no-such-venue", {})
    assert venue["venue_altitude_m"] is None
    assert venue["venue_altitude_sqrt"] == 0
    assert venue["venue_altitude_known"] == 0
    assert venue["venue_coord_precision"] == "unknown"
    age = age_features("batter", None, BASE, {})
    assert age["age_batter_years"] is None and age["age_batter_known"] == 0
    attrs = attribute_features("x", "y", "z", BASE, {})
    assert attrs["attr_batter_batting_hand"] == "unknown"
    assert attrs["attr_bowler_bowling_type"] == "unknown"
    assert attrs["attr_matchup_same_hand"] is None
    assert attrs["attr_matchup_hand_x_type"] == "unknown"
    assert attrs["age_batter_known"] == 0
    # Builder row at an unknown venue with unknown players.
    frame = build_features(*_tables([_match(_unmasked_id("unk"), BASE, [{"runs_batter": 1}])]))
    row = frame.row(0, named=True)
    assert row["venue_altitude_known"] == 0
    assert row["venue_altitude_m"] is None
    assert row["attr_batter_batting_hand"] == "unknown"
    assert row["age_batter_known"] == 0


def test_assembler_rem_parity_spot() -> None:
    order = tuple(f"bat{i}" for i in range(11))
    pool = tuple(f"bowl{i}" for i in range(5))
    bundle = SnapshotBundle()
    for i, pid in enumerate(order):
        row = {c: 0.0 for c in BATTER_SNAPSHOT_COLUMNS}
        row.update(
            batter_career_runs_per_ball=0.8 + 0.05 * i,
            batter_career_dismissal_rate=0.04 + 0.002 * i,
            batter_career_four_rate=0.1,
            batter_career_six_rate=0.03,
            batter_form_100_balls=50,
            batter_form_100_runs_per_ball=0.9 + 0.05 * i,
        )
        bundle.batter[pid] = row
    for i, pid in enumerate(pool):
        row = {c: 0.0 for c in BOWLER_SNAPSHOT_COLUMNS}
        row.update(
            bowler_career_runs_conceded_per_legal_ball=1.2 + 0.05 * i,
            bowler_career_wicket_rate_per_legal_ball=0.05,
            bowler_career_dot_rate=0.35,
            bowler_career_four_rate=0.1,
            bowler_career_six_rate=0.04,
            bowler_career_wide_rate=0.02,
            bowler_career_legal_balls=240,
            bowler_career_matches=20,
            bowler_form_100_attempts=50,
            bowler_form_100_runs_conceded_per_attempt=1.1,
        )
        bundle.bowler[pid] = row
    for batter_id in order:
        for bowler_id in pool:
            bundle.matchup[(batter_id, bowler_id)] = {c: 0.5 for c in MATCHUP_SNAPSHOT_COLUMNS}
    bundle.venue_team = {c: 2.0 for c in VENUE_TEAM_SNAPSHOT_COLUMNS}
    bundle.prior_batter = dict(bundle.batter[order[0]])
    bundle.prior_bowler = dict(bundle.bowler[pool[0]])
    context = InningsContext(
        batting_team="A",
        bowling_team="B",
        batting_order=order,
        bowling_pool=pool,
        batting_xi=order,
        bowling_xi=(*pool, *(f"bowl{i}" for i in range(5, 11))),
        batting_xi_known=True,
        bowling_xi_known=False,
        venue_id="venue-unknown-xyz",
        season_start_year=2025,
        rules_version="2024",
        innings_number=1,
        target_runs=None,
        match_date="2025-04-01",
        snapshot=bundle,
    )
    # XI bowlers outside the pool get prior-quality fill in assembler;
    # mirror that in the builder-formula call.
    for pid in context.bowling_xi:
        bundle.bowler.setdefault(pid, dict(bundle.prior_bowler))
    initial = InitialState(
        score=60,
        wickets=2,
        legal_balls=61,
        striker_pos=2,
        non_striker_pos=3,
        next_batter_pos=4,
        bowler_figures={"bowl0": {"attempts": 13, "legal": 12, "conceded": 15, "wickets": 1}},
        current_bowler_id="bowl0",
    )
    state = SimulationState([context], [1], [initial])
    state.ensure_bowler(np.array([0]))
    assembler = FeatureAssembler()
    assembler.prepare([context])
    features = assembler.assemble(state, np.array([0]))

    cap = 2.5 * 0.8 / 0.04
    expected = remaining_resource_features(
        remaining_batters=[batter_quality(bundle.batter[pid], cap) for pid in order[4:11]],
        bowling_pool=[bowler_quality(bundle.bowler[pid], "T20") for pid in context.bowling_xi],
        bowled=[12.0] + [0.0] * 10,
        prior_batter=batter_quality(bundle.prior_batter, cap),
        prior_bowler=bowler_quality(bundle.prior_bowler, "T20"),
        match_format="T20",
        balls_remaining=120 - 61,
        legal_balls_before_in_over=61 % 6,
        current_bowler_index=0,
        bat_xi_known=True,
        bowl_xi_known=False,
    )
    for column, value in expected.items():
        assert features[column][0] == pytest.approx(value, abs=1e-9), column
    assert features["venue_altitude_known"][0] == 0
    assert features["attr_batter_batting_hand"][0] == "unknown"
    assert features["age_batter_known"][0] == 0
