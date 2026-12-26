from __future__ import annotations

import json
import zipfile
from pathlib import Path

import polars as pl
import pytest

from cricket_predictor.ingest.cricsheet import (
    DataValidationError,
    build_ipl_tables,
    validate_tables,
    write_tables,
)


def _synthetic_match() -> dict:
    return {
        "meta": {"data_version": "1.3.0", "created": "2026-01-01", "revision": 1},
        "info": {
            "balls_per_over": 6,
            "city": "Test City",
            "dates": ["2026-04-01"],
            "event": {"name": "Indian Premier League", "match_number": 1},
            "gender": "male",
            "match_type": "T20",
            "outcome": {"winner": "Team A", "by": {"runs": 10}},
            "overs": 20,
            "player_of_match": ["A One"],
            "players": {
                "Team A": ["A One", "A Two"],
                "Team B": ["B One", "B Two"],
            },
            "registry": {
                "people": {
                    "A One": "a1",
                    "A Two": "a2",
                    "B One": "b1",
                    "B Two": "b2",
                },
                "venues": {"Test Ground": "venue1"},
            },
            "season": 2026,
            "team_type": "club",
            "teams": ["Team A", "Team B"],
            "toss": {"winner": "Team A", "decision": "bat"},
            "venue": "Test Ground",
        },
        "innings": [
            {
                "team": "Team A",
                "overs": [
                    {
                        "over": 0,
                        "deliveries": [
                            {
                                "actual_delivery": "0.1",
                                "batter": "A One",
                                "non_striker": "A Two",
                                "bowler": "B One",
                                "extras": {"wides": 1},
                                "runs": {"batter": 0, "extras": 1, "total": 1},
                            },
                            {
                                "actual_delivery": "0.1",
                                "batter": "A One",
                                "non_striker": "A Two",
                                "bowler": "B One",
                                "extras": {"noballs": 1},
                                "runs": {"batter": 2, "extras": 1, "total": 3},
                            },
                            {
                                "actual_delivery": "0.1",
                                "batter": "A One",
                                "non_striker": "A Two",
                                "bowler": "B One",
                                "runs": {"batter": 4, "extras": 0, "total": 4},
                            },
                            {
                                "actual_delivery": "0.2",
                                "batter": "A One",
                                "non_striker": "A Two",
                                "bowler": "B One",
                                "runs": {"batter": 0, "extras": 0, "total": 0},
                                "wickets": [
                                    {
                                        "kind": "caught",
                                        "player_out": "A One",
                                        "fielders": [{"name": "B Two"}],
                                    }
                                ],
                            },
                        ],
                    }
                ],
            },
            {
                "team": "Team B",
                "target": {"runs": 9, "overs": 20},
                "overs": [
                    {
                        "over": 0,
                        "deliveries": [
                            {
                                "actual_delivery": "0.1",
                                "batter": "B One",
                                "non_striker": "B Two",
                                "bowler": "A One",
                                "runs": {"batter": 1, "extras": 0, "total": 1},
                            }
                        ],
                    }
                ],
            },
        ],
    }


@pytest.fixture
def synthetic_archive(tmp_path: Path) -> Path:
    archive = tmp_path / "ipl_json.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("123.json", json.dumps(_synthetic_match()))
    return archive


def test_build_tables_tracks_extras_wicket_and_pre_delivery_state(synthetic_archive: Path) -> None:
    tables = build_ipl_tables(synthetic_archive)

    assert tables["matches"].height == 1
    assert tables["deliveries"].height == 5
    assert tables["players"].height == 4
    assert tables["venues"].height == 1

    first_innings = tables["deliveries"].filter(pl.col("innings_index") == 1)
    assert first_innings["score_before"].to_list() == [0, 1, 4, 8]
    assert first_innings["wickets_before"].to_list() == [0, 0, 0, 0]
    assert first_innings["legal_balls_before_in_innings"].to_list() == [0, 0, 0, 1]
    assert first_innings["is_wide"].to_list() == [True, False, False, False]
    assert first_innings["is_no_ball"].to_list() == [False, True, False, False]
    assert first_innings["is_legal_delivery"].to_list() == [False, False, True, True]
    assert first_innings["wicket_count"].to_list() == [0, 0, 0, 1]
    assert first_innings["dismissal_kinds"].to_list()[-1] == ["caught"]
    assert first_innings["players_out_ids"].to_list()[-1] == ["a1"]
    assert first_innings["fielder_ids"].to_list()[-1] == ["b2"]

    match = tables["matches"].row(0, named=True)
    assert match["competition"] == "Indian Premier League"
    assert match["format"] == "T20"
    assert match["gender"] == "male"
    assert match["season"] == "2026"
    assert match["rules_version"] == "ipl-impact-player-era"
    assert match["team_1_player_ids"] == ["a1", "a2"]

    report = validate_tables(
        tables,
        expected_counts={"matches": 1, "deliveries": 5, "players": 4, "venues": 1},
    )
    assert report["total_runs"] == 9
    assert report["total_wickets"] == 1
    assert report["legal_deliveries"] == 3
    assert report["wides"] == 1
    assert report["no_balls"] == 1


def test_validation_rejects_broken_score_progression(synthetic_archive: Path) -> None:
    tables = build_ipl_tables(synthetic_archive)
    tables["deliveries"] = tables["deliveries"].with_columns(
        pl.when(pl.col("delivery_index_in_innings") == 3)
        .then(999)
        .otherwise(pl.col("score_before"))
        .alias("score_before")
    )

    with pytest.raises(DataValidationError, match="Score-before mismatch"):
        validate_tables(tables)


def test_write_tables_round_trips_parquet(synthetic_archive: Path, tmp_path: Path) -> None:
    tables = build_ipl_tables(synthetic_archive)
    output = tmp_path / "processed"

    report = write_tables(tables, output)

    assert report["counts"] == {"matches": 1, "deliveries": 5, "players": 4, "venues": 1}
    for table in tables:
        written = pl.read_parquet(output / f"{table}.parquet")
        assert written.height == tables[table].height
        assert written.columns == tables[table].columns
    assert (output / "build_report.json").exists()
