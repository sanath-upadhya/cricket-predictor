"""Milestone 11 what-if tests: synthetic history, no artifacts/network."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from cricket_predictor.simulator.engine import EventTable
from cricket_predictor.simulator.predictors import PhaseBaselinePredictor
from cricket_predictor.whatif import (
    HistoryStore,
    branch_initial,
    build_branches,
    encode_history,
    innings_setup,
    parse_whatif_text,
    run_whatif,
    simulate_paired,
    write_history,
)

ALPHA = [f"a{i}" for i in range(11)]
BETA = [f"b{i}" for i in range(11)]
NAMES = {
    "a0": "Virat Kohli",
    "a1": "Alpha Two",
    "b0": "Jasprit Bumrah",
    "b1": "Beta Two",
}
for pid in ALPHA + BETA:
    NAMES.setdefault(pid, f"Player {pid.upper()}")


def _innings(
    match_id: str,
    match_date: date,
    innings: int,
    batting: list[str],
    bowling: list[str],
    batting_team: str,
    bowling_team: str,
    target: int | None,
    pattern: list[int],
) -> tuple[list[dict], int, int]:
    rows: list[dict] = []
    striker, non_striker, next_batter = 0, 1, 2
    score = wickets = legal = 0
    for ball in range(120):
        if wickets >= 10 or (target is not None and score >= target):
            break
        over = ball // 6
        bowler = bowling[over % 5]
        runs = pattern[ball % len(pattern)]
        wicket = ball in (30, 55, 80, 100) and wickets < 9
        if wicket:
            runs = 0
        rows.append(
            {
                "match_id": match_id,
                "match_date": match_date,
                "competition_id": "ipl",
                "innings_index": innings,
                "innings_team": batting_team,
                "bowling_team": bowling_team,
                "is_super_over": False,
                "target_runs": target,
                "target_overs": 20.0 if target is not None else None,
                "over_index": over,
                "delivery_index_in_innings": len(rows),
                "striker_id": batting[striker],
                "non_striker_id": batting[non_striker],
                "bowler_id": bowler,
                "runs_batter": runs,
                "runs_extras": 0,
                "runs_total": runs,
                "extras_byes": 0,
                "extras_leg_byes": 0,
                "extras_penalty": 0,
                "is_wide": False,
                "is_no_ball": False,
                "is_legal_delivery": True,
                "wicket_count": int(wicket),
                "dismissal_kinds": ["bowled"] if wicket else [],
                "players_out_ids": [batting[striker]] if wicket else [],
            }
        )
        score += runs
        legal = ball + 1
        if wicket:
            wickets += 1
            striker = next_batter
            next_batter += 1
        elif runs % 2:
            striker, non_striker = non_striker, striker
        if legal % 6 == 0:
            striker, non_striker = non_striker, striker
    return rows, score, wickets


def _tables() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    matches, deliveries = [], []
    specs = [
        ("m1", date(2024, 4, 1), [1, 0, 4, 1, 0, 2]),
        ("m2", date(2024, 4, 3), [0, 1, 1, 4, 0, 6]),
        ("m3", date(2025, 4, 1), [1, 4, 0, 1, 6, 1]),
        ("m2026", date(2026, 4, 1), [6, 6, 6, 6, 6, 6]),
    ]
    for match_id, match_date, pattern in specs:
        first, total, _ = _innings(
            match_id, match_date, 1, ALPHA, BETA, "Alpha", "Beta", None, pattern
        )
        second, chase, _ = _innings(
            match_id,
            match_date,
            2,
            BETA,
            ALPHA,
            "Beta",
            "Alpha",
            total + 1,
            list(reversed(pattern)),
        )
        deliveries.extend(first + second)
        matches.append(
            {
                "match_id": match_id,
                "competition_id": "ipl",
                "season": str(match_date.year),
                "match_date": match_date,
                "event_name": "Test League",
                "venue_id": "v1",
                "team_1": "Alpha",
                "team_2": "Beta",
                "team_1_player_ids": ALPHA,
                "team_2_player_ids": BETA,
                "toss_winner": "Alpha",
                "toss_decision": "bat",
                "winner": "Beta" if chase > total else "Alpha",
                "outcome_result": None,
                "outcome_by_runs": None if chase > total else total - chase,
                "outcome_by_wickets": 6 if chase > total else None,
                "rules_version": "2024",
            }
        )
    players = pl.DataFrame(
        {"player_id": ALPHA + BETA, "display_name": [NAMES[p] for p in ALPHA + BETA]}
    )
    venues = pl.DataFrame(
        {"venue_id": ["v1"], "venue_name": ["Test Stadium"], "city": ["Testville"]}
    )
    return (
        pl.DataFrame(matches, infer_schema_length=None),
        pl.DataFrame(deliveries, infer_schema_length=None),
        players,
        venues,
    )


@pytest.fixture(scope="module")
def store() -> HistoryStore:
    index, arrays = encode_history(*_tables())
    return HistoryStore(index, arrays)


def _predictor() -> PhaseBaselinePredictor:
    distribution = np.array([0.32, 0.36, 0.06, 0.01, 0.11, 0.0, 0.05, 0.05, 0.03, 0.01])
    return PhaseBaselinePredictor(
        {phase: distribution for phase in ("powerplay", "middle", "death")}, distribution
    )


def test_encoding_excludes_2026_and_round_trips(tmp_path: Path, store: HistoryStore) -> None:
    assert [m["id"] for m in store.matches] == ["m1", "m2", "m3"]
    assert all(m["eligible"] for m in store.matches)
    bundle = tmp_path / "bundle"
    summary = write_history(bundle / "data", *_tables())
    assert summary["history_matches"] == 3
    loaded = HistoryStore.load(bundle)
    assert loaded is not None
    assert loaded.search(competition="ipl", year=2025)["total"] == 1
    assert loaded.search(query="kohli")["total"] == 3
    detail = loaded.detail("m3")
    assert len(detail["innings_detail"]) == 2
    assert detail["innings_detail"][0]["overs"][0]["over"] == 1
    assert detail["innings_detail"][0]["batter_scores"][0]["name"] == "Virat Kohli"


def test_snapshot_reconstruction_matches_prior_state(store: HistoryStore) -> None:
    from cricket_predictor.simulator.snapshots import SnapshotBuilder

    matches, deliveries, _players, _venues = _tables()
    order = store.by_id["m3"]
    setup = innings_setup(store, order, 1)
    ctx = setup.context
    reference = None
    for match_date, _batch, provider in SnapshotBuilder(matches, deliveries).date_batches():
        if match_date == date(2025, 4, 1):
            reference = provider.bundle_for(
                list(ctx.batting_order),
                list(ctx.bowling_pool),
                ctx.venue_id,
                ctx.batting_team,
                ctx.bowling_team,
                competition_id="ipl",
            )
    assert reference is not None
    for name in ("batter", "bowler", "matchup"):
        mine, ref = getattr(ctx.snapshot, name), getattr(reference, name)
        assert set(mine) == set(ref)
        for key in mine:
            for column, value in mine[key].items():
                expected = ref[key][column]
                if value is None or expected is None:
                    assert value is expected
                else:
                    assert value == pytest.approx(expected, abs=1e-12)
    for column, value in ctx.snapshot.venue_team.items():
        expected = reference.venue_team[column]
        if value is None or expected is None:
            assert value is expected
        else:
            assert value == pytest.approx(expected, abs=1e-12)


def test_branch_reconstruction_matches_actual_state(store: HistoryStore) -> None:
    order = store.by_id["m3"]
    setup = innings_setup(store, order, 1)
    initial, replayed = branch_initial(setup, 60)
    assert initial.score == sum(d["runs_total"] for d in replayed)
    assert initial.legal_balls == 60
    assert initial.wickets == sum(d["wicket_count"] for d in replayed)
    striker_id = setup.context.batting_order[initial.striker_pos]
    assert striker_id == setup.deliveries[60]["striker_id"]
    assert len(initial.sequence) == 12


def test_edit_validation(store: HistoryStore) -> None:
    order = store.by_id["m3"]
    with pytest.raises(ValueError, match="never reached"):
        build_branches(
            store, order, 1, 0, {"type": "dismiss_batter_at_score", "player_id": "a0", "score": 500}
        )
    with pytest.raises(ValueError, match="not above"):
        build_branches(store, order, 2, 10, {"type": "change_target", "target_runs": 10})
    with pytest.raises(ValueError, match="not-yet-batted|not batted|have not batted"):
        build_branches(
            store,
            order,
            1,
            60,
            {"type": "swap_batting_order", "player_id": "a0", "other_player_id": "a10"},
        )
    with pytest.raises(ValueError, match="Unknown edit type"):
        build_branches(store, order, 1, 0, {"type": "toss_flip"})
    unedited, edited, info = build_branches(
        store,
        order,
        1,
        0,
        {"type": "dismiss_batter_at_score", "player_id": "a0", "score": 20},
    )
    assert edited.initial.wickets == unedited.initial.wickets + 1
    assert "dismissed on" in info["description"]


def test_crn_paired_delta_variance_below_independent(store: HistoryStore) -> None:
    order = store.by_id["m3"]
    unedited, edited, _info = build_branches(
        store,
        order,
        1,
        0,
        {"type": "dismiss_batter_at_score", "player_id": "a0", "score": 20},
    )
    contexts = [unedited.context, edited.context]
    initials = [unedited.initial, edited.initial]
    paired = simulate_paired(contexts, initials, _predictor(), EventTable.canonical(), 500, 7)
    independent = simulate_paired(
        contexts,
        initials,
        _predictor(),
        EventTable.canonical(),
        500,
        7,
        common_random_numbers=False,
    )
    paired_delta = paired[1]["score"] - paired[0]["score"]
    independent_delta = independent[1]["score"] - independent[0]["score"]
    # Measured on this fixture: paired variance ~28 vs ~660 independent
    # (common random numbers remove the shared match randomness).
    assert paired_delta.var() < independent_delta.var() / 4
    assert paired_delta.mean() == pytest.approx(independent_delta.mean(), abs=2.0)


def test_natural_language_parser(store: HistoryStore) -> None:
    parsed = parse_whatif_text(
        store,
        match_id="m3",
        innings_number=1,
        branch_index=0,
        text="what if Kohli got out on 20",
    )
    assert parsed["parsed"] is True
    assert parsed["edit"] == {
        "type": "dismiss_batter_at_score",
        "player_id": "a0",
        "score": 20,
    }
    parsed = parse_whatif_text(
        store,
        match_id="m3",
        innings_number=2,
        branch_index=90,
        text="what if that six was a dot",
    )
    assert parsed["edit"]["type"] == "flip_outcome"
    assert parsed["edit"]["to_runs"] == 0
    assert parsed["edit"]["expected_from"] == 6
    parsed = parse_whatif_text(
        store,
        match_id="m3",
        innings_number=2,
        branch_index=0,
        text="what if the target was 180",
    )
    assert parsed["edit"] == {"type": "change_target", "target_runs": 180}
    parsed = parse_whatif_text(
        store,
        match_id="m3",
        innings_number=1,
        branch_index=0,
        text="what if Bumrah bowled the 18th over",
    )
    assert parsed["edit"]["type"] == "change_bowler_over"
    assert parsed["edit"]["over"] == 18
    unparsed = parse_whatif_text(
        store,
        match_id="m3",
        innings_number=1,
        branch_index=0,
        text="what if it had rained",
    )
    assert unparsed["parsed"] is False
    assert unparsed["examples"]


def test_run_whatif_end_to_end(store: HistoryStore, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CRICKET_PARTICLE_FILTER", "0")
    result = run_whatif(
        store,
        _predictor(),
        EventTable.canonical(),
        match_id="m3",
        innings_number=1,
        branch_index=0,
        edit={"type": "dismiss_batter_at_score", "player_id": "a0", "score": 20},
        n_sims=200,
        seed=11,
    )
    assert result["common_random_numbers"] is True
    assert result["actual"]["winner"] in ("Alpha", "Beta")
    for side in ("unedited", "edited"):
        win = result[side]["win_probability"]
        assert sum(win.values()) == pytest.approx(1.0)
        assert result[side]["total"]["p10"] <= result[side]["total"]["median"]
    assert "win_probability" in result["delta"]
    assert result["conditions"]["enabled"] is False
    assert any("not causal proof" in note for note in result["assumptions"])


def test_whatif_api_paths(store: HistoryStore, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from cricket_predictor.api.app import create_app
    from cricket_predictor.api.service import PredictorService
    from cricket_predictor.simulator.snapshots import SnapshotBundle

    monkeypatch.setenv("CRICKET_PARTICLE_FILTER", "0")

    class _Snapshots:
        def bundle_for(self, batting_order, bowling_pool, *_args, **_kwargs):
            return SnapshotBundle(
                batter={p: {} for p in batting_order},
                bowler={p: {} for p in bowling_pool},
                matchup={},
                venue_team={},
            )

    metadata = {
        "model_version": "test",
        "competitions": [{"competition_id": "ipl", "name": "IPL", "teams": [], "venues": []}],
        "players": [],
        "venues": [],
        "teams": [],
        "seasons": ["2025"],
        "default_sims": 2000,
        "max_sims": 5000,
    }
    service = PredictorService(
        "unused",
        predictor=_predictor(),
        snapshot_provider=_Snapshots(),
        event_table=EventTable.canonical(),
        metadata=metadata,
        history_store=store,
    )
    client = TestClient(create_app(service=service))
    assert client.get("/api/metadata").json()["whatif_available"] is True
    listing = client.get("/api/whatif/matches", params={"competition": "ipl"})
    assert listing.status_code == 200
    assert listing.json()["total"] == 3
    detail = client.get("/api/whatif/matches/m3")
    assert detail.status_code == 200
    assert client.get("/api/whatif/matches/nope").status_code == 404
    parsed = client.post(
        "/api/whatif/parse",
        json={
            "match_id": "m3",
            "innings": 1,
            "branch_index": 0,
            "text": "what if Kohli got out on 20",
        },
    )
    assert parsed.json()["parsed"] is True
    simulated = client.post(
        "/api/whatif/simulate",
        json={
            "match_id": "m3",
            "innings": 2,
            "branch_index": 60,
            "edit": {"type": "change_target", "target_runs": 300},
            "n_sims": 200,
            "seed": 3,
        },
    )
    assert simulated.status_code == 200, simulated.text
    assert simulated.json()["chase_method"] == "monte-carlo"
    bad = client.post(
        "/api/whatif/simulate",
        json={
            "match_id": "m3",
            "innings": 2,
            "branch_index": 60,
            "edit": {"type": "change_target", "target_runs": 10},
            "n_sims": 200,
            "seed": 3,
        },
    )
    assert bad.status_code == 422


def test_run_whatif_exact_dp_endgame(store: HistoryStore, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CRICKET_PARTICLE_FILTER", "0")
    result = run_whatif(
        store,
        _predictor(),
        EventTable.canonical(),
        match_id="m3",
        innings_number=2,
        branch_index=110,
        edit={"type": "flip_outcome", "to_runs": 0},
        n_sims=200,
        seed=5,
    )
    assert result["chase_method"] == "exact-dp"
    assert result["dp"] is not None
    assert max(result["dp"]["discarded_mass"]) < 0.01
    assert sum(result["edited"]["win_probability"].values()) == pytest.approx(1.0)
