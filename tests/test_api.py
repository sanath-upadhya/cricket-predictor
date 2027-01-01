"""Milestone 7 API tests: synthetic bundle parts, no network/artifacts.

The real neural ensemble is replaced by the phase-baseline predictor
behind the same protocol, and snapshots by an in-memory bundle, so CI
needs neither torch nor the serving bundle. Bundle building itself is
tested against tiny synthetic Parquet tables.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from cricket_predictor.api.app import create_app  # noqa: E402
from cricket_predictor.api.bundle import BundleError, build_bundle, check_bundle  # noqa: E402
from cricket_predictor.api.service import PredictorService  # noqa: E402
from cricket_predictor.evaluation.metrics import OUTCOME_CLASSES  # noqa: E402
from cricket_predictor.simulator.engine import EventTable  # noqa: E402
from cricket_predictor.simulator.predictors import PhaseBaselinePredictor  # noqa: E402
from cricket_predictor.simulator.snapshots import SnapshotBundle  # noqa: E402

BATTERS = [f"batter-{i}" for i in range(11)]
BOWLERS = [f"bowler-{i}" for i in range(6)]


class _FakeSnapshots:
    def bundle_for(
        self,
        batting_order,
        bowling_pool,
        venue_id,
        batting_team,
        bowling_team,
        competition_id="ipl",
        batting_xi=None,
        bowling_xi=None,
    ):
        return SnapshotBundle(
            batter={p: {} for p in batting_order},
            bowler={p: {} for p in bowling_pool},
            matchup={},
            venue_team={},
        )


def _metadata() -> dict:
    players = [
        {
            "player_id": p,
            "name": p.title(),
            "balls_faced": 100,
            "balls_bowled": 0,
            "last_seen": "2025-05-01",
        }
        for p in BATTERS
    ] + [
        {
            "player_id": p,
            "name": p.title(),
            "balls_faced": 0,
            "balls_bowled": 100,
            "last_seen": "2025-05-01",
        }
        for p in BOWLERS
    ]
    return {
        "model_version": "test",
        "snapshot_as_of": "end of IPL 2025",
        "players": players,
        "venues": [{"venue_id": "v1", "name": "Test Stadium", "city": "Testville"}],
        "teams": [
            {
                "name": "Team A",
                "last_season": "2025",
                "squad": [{"player_id": p, "name": p} for p in BATTERS],
            },
            {
                "name": "Team B",
                "last_season": "2025",
                "squad": [{"player_id": p, "name": p} for p in BOWLERS + BATTERS[:5]],
            },
        ],
        "seasons": ["2025"],
        "default_sims": 2000,
        "max_sims": 5000,
    }


@pytest.fixture(scope="module")
def client() -> TestClient:
    distribution = np.array([0.35, 0.35, 0.05, 0.01, 0.10, 0.0, 0.05, 0.05, 0.03, 0.01])
    predictor = PhaseBaselinePredictor(
        {phase: distribution for phase in ("powerplay", "middle", "death")},
        distribution,
    )
    service = PredictorService(
        "unused-in-tests",
        predictor=predictor,
        snapshot_provider=_FakeSnapshots(),
        event_table=EventTable.canonical(),
        metadata=_metadata(),
    )
    return TestClient(create_app(service=service))


def test_health_and_metadata(client: TestClient) -> None:
    health = client.get("/api/healthz")
    assert health.status_code == 200
    assert health.json()["bundle_loaded"] is True
    metadata = client.get("/api/metadata").json()
    assert metadata["teams"][0]["name"] == "Team A"
    assert metadata["max_sims"] == 5000


def test_next_ball_distribution(client: TestClient) -> None:
    response = client.post(
        "/api/predict/next-ball",
        json={
            "batting_team": "Team A",
            "bowling_team": "Team B",
            "striker_id": BATTERS[0],
            "non_striker_id": BATTERS[1],
            "bowler_id": BOWLERS[0],
            "venue_id": "v1",
            "innings_number": 2,
            "over": 15,
            "ball_in_over": 2,
            "score": 140,
            "wickets": 4,
            "target_runs": 181,
            "striker_runs": 52,
            "striker_balls": 30,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    outcomes = [entry["outcome"] for entry in body["distribution"]]
    assert outcomes == list(OUTCOME_CLASSES)
    assert sum(entry["probability"] for entry in body["distribution"]) == pytest.approx(1.0)
    assert body["wicket_probability"] == pytest.approx(0.05)
    assert body["expected_runs"] > 0


def test_next_ball_validation(client: TestClient) -> None:
    # Chase without a target, and target already reached: both 422.
    base = {
        "batting_team": "Team A",
        "bowling_team": "Team B",
        "striker_id": BATTERS[0],
        "non_striker_id": BATTERS[1],
        "bowler_id": BOWLERS[0],
        "innings_number": 2,
    }
    assert client.post("/api/predict/next-ball", json=base).status_code == 422
    reached = {**base, "target_runs": 100, "score": 100}
    assert client.post("/api/predict/next-ball", json=reached).status_code == 422


def test_simulate_chase(client: TestClient) -> None:
    response = client.post(
        "/api/simulate",
        json={
            "batting_team": "Team A",
            "bowling_team": "Team B",
            "batting_order": BATTERS,
            "bowling_pool": BOWLERS,
            "venue_id": "v1",
            "innings_number": 2,
            "over": 10,
            "ball_in_over": 0,
            "score": 90,
            "wickets": 2,
            "target_runs": 181,
            "striker_id": BATTERS[0],
            "non_striker_id": BATTERS[1],
            "current_bowler_id": BOWLERS[0],
            "n_sims": 200,
            "seed": 7,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    chase = body["innings"]["chase"]
    assert chase["win"] + chase["tie"] + chase["loss"] == pytest.approx(1.0)
    assert body["innings"]["final_score"]["median"] >= 90
    assert body["next_over"]["runs"]["mean"] > 0
    assert len(body["batters"]) == 11
    assert len(body["bowlers"]) == 6
    assert sum(b["probability"] for b in body["final_score_histogram"]) == pytest.approx(1.0)


def test_simulate_chase_method_labelling(client: TestClient) -> None:
    base = {
        "batting_team": "Team A",
        "bowling_team": "Team B",
        "batting_order": BATTERS,
        "bowling_pool": BOWLERS,
        "venue_id": "v1",
        "innings_number": 2,
        "target_runs": 181,
        "striker_id": BATTERS[0],
        "non_striker_id": BATTERS[1],
        "current_bowler_id": BOWLERS[0],
        "n_sims": 200,
        "seed": 7,
    }
    # Endgame (12 balls left): exact DP replaces the MC chase estimate.
    endgame = client.post(
        "/api/simulate",
        json={**base, "over": 18, "ball_in_over": 0, "score": 156, "wickets": 6},
    ).json()
    assert endgame["innings"]["chase_method"] == "exact-dp"
    assert endgame["innings"]["chase_discarded_mass"] < 0.01
    chase = endgame["innings"]["chase"]
    assert chase["win"] + chase["tie"] + chase["loss"] == pytest.approx(1.0)
    assert "chase_mc" in endgame["innings"]
    # Earlier chase: Monte Carlo, labelled as such.
    early = client.post(
        "/api/simulate",
        json={**base, "over": 10, "ball_in_over": 0, "score": 90, "wickets": 2},
    ).json()
    assert early["innings"]["chase_method"] == "monte-carlo"
    assert "chase_discarded_mass" not in early["innings"]


def test_simulate_caps_and_validation(client: TestClient) -> None:
    base = {
        "batting_team": "Team A",
        "bowling_team": "Team B",
        "batting_order": BATTERS,
        "bowling_pool": BOWLERS,
    }
    assert client.post("/api/simulate", json={**base, "n_sims": 99999}).status_code == 422
    assert (
        client.post("/api/simulate", json={**base, "bowling_pool": BOWLERS[:3]}).status_code == 422
    )


def test_model_report(client: TestClient) -> None:
    report = client.get("/api/model-report").json()
    assert report["served_model_metrics"]["log_loss"] == pytest.approx(1.5654)
    assert "2026" in report["sealed_test"]
    assert any("Cricsheet" in s["name"] for s in report["data_sources"])


def test_unknown_api_route_is_json_404(client: TestClient) -> None:
    response = client.get("/api/nope")
    assert response.status_code == 404
    assert "detail" in response.json()


def test_missing_bundle_error_is_clear(tmp_path: Path) -> None:
    with pytest.raises(BundleError, match="build-bundle"):
        check_bundle(tmp_path / "nope")


def test_build_bundle_missing_inputs_is_clear(tmp_path: Path) -> None:
    # The full bundle build needs the real pipeline artifacts (encoder
    # refit, snapshot replay); it is exercised end-to-end locally and
    # in DEPLOYMENT.md verification. Here: missing inputs fail clearly
    # instead of writing a partial bundle.
    with pytest.raises(BundleError, match="pipeline"):
        build_bundle(tmp_path / "processed", tmp_path / "m4", tmp_path / "bundle")
    assert not (tmp_path / "bundle").exists()
