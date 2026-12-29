"""Milestone 12: men's ODI/List A generalisation tests."""

from __future__ import annotations

import numpy as np
import polars as pl

from cricket_predictor.competitions import (
    ODI_COMPETITION_IDS,
    format_of,
    phase_for_over,
    rules_version_for,
)
from cricket_predictor.features.build import build_features
from cricket_predictor.ingest.cricsheet import build_tables
from cricket_predictor.models.pooled import variant_mask
from cricket_predictor.simulator.engine import InningsContext, bowling_schedule
from cricket_predictor.simulator.particle_filter import (
    ParticleFilter,
    adjust_probabilities,
    particle_filter_enabled,
)


def test_odi_registry_and_phases() -> None:
    assert ODI_COMPETITION_IDS == ("odi", "rlc", "odc", "mcl", "ipo", "ola")
    assert format_of("odi") == "ODI" and format_of("ipl") == "T20"
    assert [phase_for_over("ODI", o) for o in (0, 9, 10, 24, 25, 39, 40, 49)] == [
        "powerplay",
        "powerplay",
        "consolidation",
        "consolidation",
        "middle",
        "middle",
        "death",
        "death",
    ]
    assert [phase_for_over("T20", o) for o in (0, 6, 15)] == ["powerplay", "middle", "death"]
    assert rules_version_for("odi", 2003).endswith("pre-powerplay-blocks")
    assert rules_version_for("odi", 2024).endswith("two-new-balls-modern")


def _odi_match(match_id: str, *, overs: int = 50) -> dict:
    deliveries = []
    for over in range(2):
        deliveries.append(
            {
                "over": over,
                "deliveries": [
                    {
                        "batter": "A1",
                        "bowler": "B1",
                        "non_striker": "A2",
                        "runs": {"batter": 1, "extras": 0, "total": 1},
                    }
                ]
                * 6,
            }
        )
    return {
        "meta": {"data_version": "1.0", "revision": 1},
        "info": {
            "match_type": "ODM",
            "gender": "male",
            "overs": overs,
            "balls_per_over": 6,
            "season": "2024",
            "dates": ["2024-06-01"],
            "teams": ["Alpha", "Beta"],
            "venue": "Ground",
            "city": "Town",
            "players": {"Alpha": ["A1", "A2"], "Beta": ["B1", "B2"]},
            "registry": {"people": {}, "venues": {}},
            "toss": {"winner": "Alpha", "decision": "bat"},
            "outcome": {"winner": "Alpha", "by": {"runs": 10}, "method": "D/L"},
            "event": {"name": "Marsh Cup"},
        },
        "innings": [{"team": "Alpha", "overs": deliveries}],
    }


def test_odi_ingest_odm_and_features(tmp_path) -> None:
    import json

    source = tmp_path / "odc"
    source.mkdir()
    (source / "1.json").write_text(json.dumps(_odi_match("1")))
    tables, report = build_tables([("odc", source)])
    assert tables["matches"]["format"].to_list() == ["ODI"]
    assert tables["matches"]["overs_per_innings"].to_list() == [50]
    assert report["competitions"]["odc"]["outcome_method_D/L"] == 1
    features = build_features(tables["matches"], tables["deliveries"])
    row = features.row(0, named=True)
    assert row["phase"] == "powerplay"
    assert row["overs_per_innings"] == 50
    assert row["innings_total_legal_balls"] == 300
    assert row["bowler_balls_remaining_allowance"] == 60
    assert row["is_shortened_innings"] is False
    # outcome_method is audit-only, never a feature.
    assert "outcome_method" not in features.columns


def test_variant_mask_odi() -> None:
    frame = pl.DataFrame({"competition_id": ["odi", "rlc", "odi"]})
    assert variant_mask(frame, "pooled").tolist() == [True, True, True]
    assert variant_mask(frame, "odi_only").tolist() == [True, False, True]


def test_odi_context_and_allocation() -> None:
    context = InningsContext(
        batting_team="Alpha",
        bowling_team="Beta",
        competition="odi",
        batting_order=tuple(f"a{i}" for i in range(11)),
        bowling_pool=tuple(f"b{i}" for i in range(5)),
        total_legal_balls=300,
        max_bowler_overs=10,
    )
    assert context.match_format == "ODI" and context.overs_per_innings == 50
    schedule = bowling_schedule(context, {}, 0, None)
    assert len(schedule) == 50
    counts = {b: schedule.count(b) for b in set(schedule)}
    assert max(counts.values()) <= 10
    assert all(schedule[i] != schedule[i + 1] for i in range(49))


def test_particle_filter_format_constants() -> None:
    base = np.full(10, 0.1)
    adjusted = adjust_probabilities(base, np.array([0.1, -0.1]), "ODI")
    assert adjusted.sum() == np.float64(1.0) or abs(adjusted.sum() - 1) < 1e-12
    pf = ParticleFilter(n_particles=64, match_format="ODI")
    pf.update(base, 1)
    assert pf.balls_observed == 1
    # ODI default is gate-controlled; env override wins for both formats.
    assert isinstance(particle_filter_enabled("ODI"), bool)
