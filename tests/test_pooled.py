"""Milestone 8 pooled men's T20: ingestion, features, live, bundle, API."""

from __future__ import annotations

import json
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from cricket_predictor.api.bundle import BundleError, check_bundle
from cricket_predictor.api.service import SerializedSnapshots
from cricket_predictor.competitions import COMPETITION_IDS
from cricket_predictor.features.build import build_features
from cricket_predictor.ingest.cricsheet import build_tables
from cricket_predictor.live import detect_competition, predictions_reason
from cricket_predictor.models.pooled import variant_mask


def _match(match_id: str, *, gender: str = "male", match_type: str = "T20") -> dict:
    return {
        "meta": {"data_version": "1.3.0", "revision": 1},
        "info": {
            "balls_per_over": 6,
            "city": "Test City",
            "dates": ["2025-04-01"],
            "event": {"name": "Test League", "match_number": 1},
            "gender": gender,
            "match_type": match_type,
            "outcome": {"winner": "Team A", "by": {"runs": 1}},
            "overs": 20,
            "players": {"Team A": ["A One", "A Two"], "Team B": ["B One", "B Two"]},
            "registry": {
                "people": {"A One": "a1", "A Two": "a2", "B One": "b1", "B Two": "b2"},
                "venues": {"Test Ground": "venue1"},
            },
            "season": "2025",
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
                                "batter": "A One",
                                "non_striker": "A Two",
                                "bowler": "B One",
                                "runs": {"batter": 1, "extras": 0, "total": 1},
                            }
                        ],
                    }
                ],
            }
        ],
    }


def _archive(path: Path, docs: dict[str, dict]) -> Path:
    with zipfile.ZipFile(path, "w") as handle:
        for name, doc in docs.items():
            handle.writestr(name, json.dumps(doc))
    return path


def test_ingestion_dedupe_and_exclusions(tmp_path: Path) -> None:
    ipl = _archive(tmp_path / "ipl.zip", {"100.json": _match("100")})
    bbl = _archive(
        tmp_path / "bbl.zip",
        {
            "100.json": _match("100"),  # duplicate across downloads
            "101.json": _match("101"),
            "102.json": _match("102", gender="female"),
            "103.json": _match("103", match_type="ODI"),
        },
    )
    tables, report = build_tables([("ipl", ipl), ("bbl", bbl)])
    assert tables["matches"].height == 2
    assert set(tables["matches"]["competition_id"].to_list()) == {"ipl", "bbl"}
    assert report["duplicate_matches_skipped"] == 1
    assert report["competitions"]["bbl"]["excluded_gender"] == 1
    assert report["competitions"]["bbl"]["excluded_format"] == 1
    assert tables["deliveries"]["competition_id"].to_list() == ["ipl", "bbl"]


def test_detect_competition() -> None:
    assert detect_competition("Indian Premier League", "IPL T20") == "ipl"
    assert detect_competition("Big Bash League", "") == "bbl"
    assert detect_competition("India tour of Australia", "1st T20I") == "t20i"
    assert detect_competition("SA20", "Match 3") == "sat"
    assert detect_competition("Women's Premier League", "WPL T20") is None
    assert detect_competition("The Hundred", "") is None
    assert detect_competition("County Championship", "") == "fc"  # M13
    assert detect_competition("ICC Men's T20 World Cup", "") == "t20i"
    assert detect_competition("Asia Cup", "T20 final") == "t20i"
    assert detect_competition("Asia Cup", "ODI final") == "odi"
    assert detect_competition("ICC Men's Cricket World Cup", "") == "odi"
    assert detect_competition("Marsh Cup", "") == "odc"
    assert detect_competition("Royal London One-Day Cup", "") == "rlc"
    assert detect_competition("Women's ODI", "") is None
    assert detect_competition("Inter-Provincial T20 Trophy", "") == "ipt"
    assert detect_competition("India tour", "3rd T20Is") == "t20i"
    assert detect_competition("SMAT", "") == "sma"
    assert detect_competition("Under-19 T20 International", "") is None
    assert detect_competition("Women's Big Bash League", "") is None
    assert set(COMPETITION_IDS) >= {"ipl", "bbl", "t20i", "ntb", "sma"}


def test_predictions_reason_supported_and_score_only() -> None:
    ok, _ = predictions_reason({"state": "in", "competition_id": "bbl", "format": "T20"})
    assert ok
    ok, reason = predictions_reason({"state": "in", "competition_id": None, "format": "ODI"})
    assert not ok and "not available" in reason
    ok, _ = predictions_reason({"state": "in", "competition_id": "t20i", "format": "ODI"})
    assert not ok
    ok, _ = predictions_reason({"state": "in", "competition_id": "odi", "format": "ODI"})
    assert ok
    ok, _ = predictions_reason({"state": "in", "competition_id": "odi", "format": "T20"})
    assert not ok


def _feature_tables(specs: list[dict]) -> tuple[pl.DataFrame, pl.DataFrame]:
    match_rows, delivery_rows = [], []
    for spec in specs:
        match_rows.append(
            {
                "match_id": spec["match_id"],
                "competition_id": spec["competition_id"],
                "match_date": spec["match_date"],
                "season": "2025",
                "rules_version": f"{spec['competition_id']}-standard",
                "venue_id": "venue1",
                "toss_winner": "Team A",
                "toss_decision": "bat",
                "overs_per_innings": 20,
                "balls_per_over": 6,
            }
        )
        for i, runs in enumerate(spec["runs"]):
            delivery_rows.append(
                {
                    "delivery_id": f"{spec['match_id']}:1:{i + 1}",
                    "match_id": spec["match_id"],
                    "innings_index": 1,
                    "innings_team": "Team A",
                    "bowling_team": "Team B",
                    "is_super_over": False,
                    "target_runs": None,
                    "target_overs": None,
                    "over_index": 0,
                    "delivery_index_in_innings": i + 1,
                    "delivery_index_in_over": i + 1,
                    "legal_balls_before_in_innings": i,
                    "legal_balls_before_in_over": i,
                    "score_before": sum(spec["runs"][:i]),
                    "wickets_before": 0,
                    "striker_id": "a1",
                    "non_striker_id": "a2",
                    "bowler_id": "b1",
                    "runs_batter": runs,
                    "runs_extras": 0,
                    "runs_total": runs,
                    "extras_byes": 0,
                    "extras_leg_byes": 0,
                    "extras_penalty": 0,
                    "is_wide": False,
                    "is_no_ball": False,
                    "is_legal_delivery": True,
                    "wicket_count": 0,
                    "dismissal_kinds": [],
                    "players_out_ids": [],
                }
            )
    return pl.DataFrame(match_rows), pl.DataFrame(delivery_rows)


def test_features_cross_competition_form_and_same_date_isolation() -> None:
    specs = [
        {
            "match_id": "m1",
            "competition_id": "bbl",
            "match_date": date(2025, 1, 1),
            "runs": [4, 4],
        },
        {
            "match_id": "m2",
            "competition_id": "ipl",
            "match_date": date(2025, 1, 1),  # same date: must not see m1
            "runs": [1],
        },
        {
            "match_id": "m3",
            "competition_id": "ipl",
            "match_date": date(2025, 1, 3),  # later: form carries from BBL
            "runs": [1],
        },
    ]
    matches, deliveries = _feature_tables(specs)
    features = build_features(matches, deliveries).sort(
        ["match_date", "match_id", "delivery_index_in_innings"]
    )
    by_match = {row["match_id"]: row for row in features.iter_rows(named=True)}
    assert by_match["m2"]["batter_career_balls_faced"] == 0
    assert by_match["m3"]["batter_career_balls_faced"] == 3
    assert by_match["m3"]["competition"] == "ipl"
    assert by_match["m3"]["batting_team"] == "ipl:Team A"
    # Venue/team priors are per competition: IPL venue prior sees only m2.
    assert by_match["m3"]["venue_prior_matches"] == 1
    assert by_match["m3"]["batting_team_prior_matches"] == 1


def test_variant_mask_restricted() -> None:
    frame = pl.DataFrame(
        {
            "competition_id": ["t20i", "t20i", "ipl"],
            "batting_team": ["t20i:India", "t20i:Nepal", "ipl:Team A"],
            "bowling_team": ["t20i:Australia", "t20i:India", "ipl:Team B"],
        }
    )
    assert variant_mask(frame, "all").tolist() == [True, True, True]
    assert variant_mask(frame, "restricted").tolist() == [True, False, True]


def test_serialized_snapshots_v3_layout(tmp_path: Path) -> None:
    state = tmp_path / "state" / "pooled"
    state.mkdir(parents=True)
    index = {
        "batter_columns": ["batter_career_balls_faced"],
        "bowler_columns": ["bowler_career_attempts"],
        "matchup_columns": ["matchup_balls_faced"],
        "venue_columns": ["venue_prior_matches"],
        "team_batting_columns": ["batting_team_prior_matches"],
        "team_bowling_columns": ["bowling_team_prior_matches"],
        "batter_keys": ["__unknown__", "a1"],
        "bowler_keys": ["__unknown__", "b1"],
        "matchup_keys": [["a1", "b1"]],
        "venue_keys": [["__unknown__", "__unknown__"], ["bbl", "venue1"]],
        "team_keys": [
            ["__unknown__", "__unknown__"],
            ["bbl", "Team A"],
            ["bbl", "Team B"],
        ],
        "unknown_key": "__unknown__",
    }
    (state / "snapshots_index.json").write_text(json.dumps(index))
    np.savez_compressed(
        state / "snapshots.npz",
        batter=np.array([[0.0], [10.0]]),
        bowler=np.array([[0.0], [8.0]]),
        matchup=np.array([[0.0], [3.0]]),
        venue=np.array([[0.0], [5.0]]),
        team_batting=np.array([[0.0], [7.0], [9.0]]),
        team_bowling=np.array([[0.0], [7.0], [9.0]]),
    )
    snapshots = SerializedSnapshots(state)
    bundle = snapshots.bundle_for(
        ["a1"], ["b1"], "venue1", "Team A", "Team B", competition_id="bbl"
    )
    assert bundle.batter["a1"]["batter_career_balls_faced"] == 10.0
    assert bundle.venue_team["venue_prior_matches"] == 5.0
    assert bundle.venue_team["batting_team_prior_matches"] == 7.0
    assert bundle.venue_team["bowling_team_prior_matches"] == 9.0
    # Unknown competition context falls back to priors (row 0).
    other = snapshots.bundle_for(["a1"], ["b1"], "venue1", "Team A", "Team B", competition_id="psl")
    assert other.venue_team["venue_prior_matches"] == 0.0


def test_check_bundle_v3_and_missing(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    (bundle / "models" / "pooled").mkdir(parents=True)
    (bundle / "state" / "pooled").mkdir(parents=True)
    (bundle / "data").mkdir(parents=True)
    (bundle / "manifest.json").write_text(
        json.dumps({"bundle_format_version": 3, "model_version": "m8", "dual_bundle": False})
    )
    with pytest.raises(BundleError, match="missing"):
        check_bundle(bundle)
    for name in (
        "models/pooled/encoder.json",
        "models/pooled/vocabs.json",
        "models/pooled/metrics.json",
        "state/pooled/snapshots.npz",
        "state/pooled/snapshots_index.json",
        "state/event_table.npz",
        "data/metadata.json",
        "models/pooled/full_seed42.pt",
    ):
        (bundle / name).write_bytes(b"x")
    assert check_bundle(bundle)["bundle_format_version"] == 3


def test_check_bundle_dual_requires_ipl_route(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    (bundle / "models" / "pooled").mkdir(parents=True)
    (bundle / "state" / "pooled").mkdir(parents=True)
    (bundle / "data").mkdir(parents=True)
    (bundle / "manifest.json").write_text(
        json.dumps({"bundle_format_version": 3, "model_version": "m8", "dual_bundle": True})
    )
    for name in (
        "models/pooled/encoder.json",
        "models/pooled/vocabs.json",
        "models/pooled/metrics.json",
        "state/pooled/snapshots.npz",
        "state/pooled/snapshots_index.json",
        "state/event_table.npz",
        "data/metadata.json",
        "models/pooled/full_seed42.pt",
    ):
        (bundle / name).write_bytes(b"x")
    with pytest.raises(BundleError, match="models/ipl"):
        check_bundle(bundle)
