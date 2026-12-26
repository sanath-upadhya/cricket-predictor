from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
from polars.testing import assert_frame_equal

from cricket_predictor.cli import main
from cricket_predictor.features import (
    FEATURE_COLUMNS,
    KEY_COLUMNS,
    LABEL_COLUMNS,
    build_features,
)


def _tables(match_specs: list[dict[str, Any]]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build minimal canonical tables; pre-delivery state is derived in order."""
    match_rows = []
    delivery_rows = []
    for spec in match_specs:
        match_rows.append(
            {
                "match_id": spec["match_id"],
                "match_date": spec["match_date"],
                "season": spec.get("season", "2026"),
                "rules_version": "test-era",
                "venue_id": spec.get("venue_id", "venue1"),
                "toss_winner": spec.get("toss_winner", "Team A"),
                "toss_decision": spec.get("toss_decision", "bat"),
                "overs_per_innings": 20,
                "balls_per_over": 6,
            }
        )
        state: dict[int, dict[str, int]] = {}
        over_counts: dict[tuple[int, int], int] = {}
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
            delivery["runs_total"] = raw.get(
                "runs_total", delivery["runs_batter"] + delivery["runs_extras"]
            )
            delivery["is_legal_delivery"] = not (delivery["is_wide"] or delivery["is_no_ball"])
            innings_state = state.setdefault(
                delivery["innings_index"], {"score": 0, "wickets": 0, "legal": 0, "index": 0}
            )
            over_key = (delivery["innings_index"], delivery["over_index"])
            over_counts[over_key] = over_counts.get(over_key, 0) + 1
            legal_in_over = sum(
                1
                for previous in delivery_rows
                if previous["match_id"] == spec["match_id"]
                and previous["innings_index"] == delivery["innings_index"]
                and previous["over_index"] == delivery["over_index"]
                and previous["is_legal_delivery"]
            )
            innings_state["index"] += 1
            delivery_rows.append(
                {
                    "delivery_id": (
                        f"{spec['match_id']}:{delivery['innings_index']}:{innings_state['index']}"
                    ),
                    "match_id": spec["match_id"],
                    "delivery_index_in_innings": innings_state["index"],
                    "delivery_index_in_over": over_counts[over_key],
                    "legal_balls_before_in_innings": innings_state["legal"],
                    "legal_balls_before_in_over": legal_in_over,
                    "score_before": innings_state["score"],
                    "wickets_before": innings_state["wickets"],
                    **delivery,
                }
            )
            innings_state["score"] += delivery["runs_total"]
            innings_state["wickets"] += delivery["wicket_count"]
            innings_state["legal"] += int(delivery["is_legal_delivery"])
    matches = pl.DataFrame(match_rows)
    deliveries = pl.DataFrame(
        delivery_rows,
        schema_overrides={"target_runs": pl.Int64, "target_overs": pl.Float64},
    )
    return matches, deliveries


def _match(match_id: str, match_date: date, deliveries: list[dict[str, Any]], **kwargs: Any):
    return {"match_id": match_id, "match_date": match_date, "deliveries": deliveries, **kwargs}


def test_future_match_cannot_change_earlier_feature_rows() -> None:
    early = [
        _match("m1", date(2026, 4, 1), [{"runs_batter": 4}, {"runs_batter": 1}]),
        _match("m2", date(2026, 4, 3), [{"runs_batter": 6}, {"runs_batter": 0}]),
    ]
    baseline = build_features(*_tables(early))

    # A future match full of boundaries and wickets, at the same venue with
    # the same players, must not move any earlier row (the Milestone 2 gate).
    future = _match(
        "m3",
        date(2026, 4, 5),
        [{"runs_batter": 6}] * 12
        + [
            {
                "runs_batter": 0,
                "wicket_count": 1,
                "dismissal_kinds": ["bowled"],
                "players_out_ids": ["a1"],
            }
        ],
    )
    with_future = build_features(*_tables([*early, future]))
    assert_frame_equal(with_future.head(baseline.height), baseline)

    # Altering that future match's outcomes likewise changes nothing earlier.
    altered_future = _match("m3", date(2026, 4, 5), [{"runs_batter": 0}] * 13)
    with_altered = build_features(*_tables([*early, altered_future]))
    assert_frame_equal(with_altered.head(baseline.height), baseline)


def test_current_delivery_outcome_does_not_change_its_own_features() -> None:
    dot = _match("m1", date(2026, 4, 1), [{"runs_batter": 0}, {"runs_batter": 1}])
    six = _match("m1", date(2026, 4, 1), [{"runs_batter": 6}, {"runs_batter": 1}])
    dot_row = build_features(*_tables([dot])).row(0, named=True)
    six_row = build_features(*_tables([six])).row(0, named=True)

    for column in FEATURE_COLUMNS:
        assert dot_row[column] == six_row[column], column
    assert dot_row["label_outcome_class"] == "0"
    assert six_row["label_outcome_class"] == "6"


def test_career_and_form_are_prior_match_only() -> None:
    matches = [
        _match("m1", date(2026, 4, 1), [{"runs_batter": 4}, {"runs_batter": 2}]),
        _match(
            "m2",
            date(2026, 4, 3),
            [{"runs_batter": 6}, {"runs_batter": 6}, {"runs_batter": 6}],
        ),
    ]
    features = build_features(*_tables(matches))
    second_match = features.filter(pl.col("match_id") == "m2")

    # Earlier balls in the same match update current-innings state but never
    # career/form exposure, which is frozen at match start.
    assert second_match["batter_career_balls_faced"].to_list() == [2, 2, 2]
    assert second_match["batter_form_30_balls"].to_list() == [2, 2, 2]
    assert second_match["batter_form_30_runs_per_ball"].to_list() == [3.0, 3.0, 3.0]
    assert second_match["batter_runs_innings"].to_list() == [0, 6, 12]
    assert second_match["matchup_balls_faced"].to_list() == [2, 2, 2]
    assert second_match["venue_prior_matches"].to_list() == [1, 1, 1]
    # Shrunk toward the prior global mean (3.0 here), so between raw and prior
    # is degenerate; exposure is what distinguishes it from an unseen player.
    assert second_match["batter_days_since_prev_match"].to_list() == [2, 2, 2]


def test_same_date_matches_share_prior_snapshot() -> None:
    matches = [
        _match("m1", date(2026, 4, 1), [{"runs_batter": 6}] * 6),
        _match("m2", date(2026, 4, 1), [{"runs_batter": 1}]),
    ]
    features = build_features(*_tables(matches))
    second = features.filter(pl.col("match_id") == "m2").row(0, named=True)
    assert second["batter_career_balls_faced"] == 0
    assert second["venue_prior_matches"] == 0


def test_unseen_players_and_chase_handling() -> None:
    match = _match(
        "m1",
        date(2026, 4, 1),
        [
            {"runs_batter": 1},
            {
                "innings_index": 2,
                "innings_team": "Team B",
                "bowling_team": "Team A",
                "striker_id": "b1",
                "non_striker_id": "b2",
                "bowler_id": "a1",
                "target_runs": 50,
                "target_overs": 20.0,
                "runs_batter": 0,
            },
        ],
    )
    features = build_features(*_tables([match]))
    first, chase = features.row(0, named=True), features.row(1, named=True)

    assert first["batter_career_balls_faced"] == 0
    assert first["batter_career_runs_per_ball"] == 1.30  # neutral prior mean
    assert first["batter_form_30_balls"] == 0
    assert first["batter_form_30_runs_per_ball"] is None
    assert first["batter_days_since_prev_match"] is None
    assert first["venue_prior_matches"] == 0
    assert first["is_chase"] is False
    assert first["target_runs"] is None
    assert first["runs_required"] is None
    assert first["required_run_rate"] is None
    assert first["current_run_rate"] is None

    assert chase["is_chase"] is True
    assert chase["runs_required"] == 50
    assert chase["legal_balls_remaining"] == 120
    assert chase["required_run_rate"] == 2.5
    assert chase["batting_team_won_toss"] is False


def test_wide_and_no_ball_exposure_semantics() -> None:
    matches = [
        _match(
            "m1",
            date(2026, 4, 1),
            [
                {"is_wide": True, "runs_extras": 1},
                {"is_no_ball": True, "runs_batter": 2, "runs_extras": 1},
                {"runs_batter": 4},
            ],
        ),
        _match("m2", date(2026, 4, 3), [{"runs_batter": 1}]),
    ]
    features = build_features(*_tables(matches))
    first_match = features.filter(pl.col("match_id") == "m1")
    # A wide is not a ball faced; a no-ball is. Neither is a legal ball bowled.
    assert first_match["batter_balls_faced_innings"].to_list() == [0, 0, 1]
    assert first_match["bowler_legal_balls_match"].to_list() == [0, 0, 0]
    assert first_match["bowler_attempts_match"].to_list() == [0, 1, 2]
    assert first_match["label_delivery_type"].to_list() == ["wide", "no_ball", "legal"]

    next_match = features.filter(pl.col("match_id") == "m2").row(0, named=True)
    assert next_match["batter_career_balls_faced"] == 2
    assert next_match["bowler_career_legal_balls"] == 1
    assert next_match["bowler_career_attempts"] == 3
    assert next_match["matchup_balls_faced"] == 2
    assert next_match["bowler_career_wide_rate"] > 0
    assert next_match["bowler_career_no_ball_rate"] > 0


def test_recent_form_windows_use_only_previous_balls() -> None:
    first = _match(
        "m1",
        date(2026, 4, 1),
        [{"runs_batter": 1, "over_index": index // 6} for index in range(35)],
    )
    second = _match("m2", date(2026, 4, 3), [{"runs_batter": 0}])
    features = build_features(*_tables([first, second]))
    row = features.filter(pl.col("match_id") == "m2").row(0, named=True)
    assert row["batter_form_30_balls"] == 30
    assert row["batter_form_100_balls"] == 35
    assert row["batter_form_300_balls"] == 35
    assert row["batter_form_30_runs_per_ball"] == 1.0
    assert row["bowler_form_30_attempts"] == 30


def test_labels_are_separated_from_features() -> None:
    match = _match(
        "m1",
        date(2026, 4, 1),
        [
            {
                "is_wide": True,
                "runs_extras": 1,
                "wicket_count": 1,
                "dismissal_kinds": ["stumped"],
                "players_out_ids": ["a1"],
            },
            {
                "striker_id": "a3",
                "runs_batter": 1,
                "wicket_count": 1,
                "dismissal_kinds": ["run out"],
                "players_out_ids": ["a2"],
            },
        ],
    )
    features = build_features(*_tables([match]))
    assert features.columns == KEY_COLUMNS + FEATURE_COLUMNS + LABEL_COLUMNS
    assert not set(FEATURE_COLUMNS) & set(LABEL_COLUMNS)
    assert not set(FEATURE_COLUMNS) & set(KEY_COLUMNS)
    assert not any(column.startswith("label_") for column in FEATURE_COLUMNS)

    stumped, run_out = features.row(0, named=True), features.row(1, named=True)
    assert stumped["label_outcome_class"] == "wide"
    assert stumped["label_wicket"] is True
    assert stumped["label_bowler_wicket"] is True
    assert run_out["label_outcome_class"] == "wicket"
    assert run_out["label_wicket"] is True
    assert run_out["label_bowler_wicket"] is False
    assert run_out["label_striker_dismissed"] is False


def test_partnership_position_and_spell_state() -> None:
    deliveries = [
        {"runs_batter": 4},
        {
            "runs_batter": 0,
            "wicket_count": 1,
            "dismissal_kinds": ["bowled"],
            "players_out_ids": ["a1"],
        },
        {"striker_id": "a3", "runs_batter": 2},
    ]
    features = build_features(*_tables([_match("m1", date(2026, 4, 1), deliveries)]))
    assert features["batter_batting_position"].to_list() == [1, 1, 3]
    assert features["partnership_runs"].to_list() == [0, 4, 0]
    assert features["partnership_balls"].to_list() == [0, 1, 0]

    spell_deliveries = [
        {"over_index": 0, "bowler_id": "b1", "runs_batter": 1},
        {"over_index": 1, "bowler_id": "b2", "runs_batter": 1},
        {"over_index": 2, "bowler_id": "b1", "runs_batter": 1},
        {"over_index": 3, "bowler_id": "b2", "runs_batter": 1},
        {"over_index": 4, "bowler_id": "b3", "runs_batter": 1},
        {"over_index": 5, "bowler_id": "b1", "runs_batter": 1},
    ]
    spell = build_features(*_tables([_match("m1", date(2026, 4, 1), spell_deliveries)]))
    b1_rows = spell.filter(pl.col("bowler_id") == "b1")
    # One rest over keeps the spell; two rest overs start a new spell.
    assert b1_rows["bowler_legal_balls_current_spell"].to_list() == [0, 1, 0]
    assert b1_rows["bowler_overs_since_last_bowled"].to_list() == [None, 1, 2]


def test_build_features_cli_writes_parquet_and_report(tmp_path: Path, capsys: Any) -> None:
    matches, deliveries = _tables(
        [_match("m1", date(2026, 4, 1), [{"runs_batter": 1}, {"runs_batter": 4}])]
    )
    matches.write_parquet(tmp_path / "matches.parquet")
    deliveries.write_parquet(tmp_path / "deliveries.parquet")

    assert (
        main(["build-features", "--input-dir", str(tmp_path), "--output-dir", str(tmp_path)]) == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["rows"] == 2
    assert report["feature_columns"] == len(FEATURE_COLUMNS)
    written = pl.read_parquet(tmp_path / "features.parquet")
    assert written.height == 2
    assert (tmp_path / "features_build_report.json").exists()
