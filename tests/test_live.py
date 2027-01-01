"""Live mode tests: synthetic feed payloads, no network."""

from __future__ import annotations

import pytest

from cricket_predictor.live import (
    CrexCrawlerAdapter,
    FeedError,
    LiveFeedService,
    NameMapper,
    SportskeedaCrawlerAdapter,
    _dedupe_matches,
    parse_cricbuzz_list,
    parse_cricbuzz_match,
    parse_header,
    parse_summary,
)

fastapi = pytest.importorskip("fastapi")
import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from cricket_predictor.api.app import create_app  # noqa: E402
from cricket_predictor.api.service import PredictorService  # noqa: E402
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


def _service():
    dist = np.array([0.35, 0.35, 0.05, 0.01, 0.10, 0.0, 0.05, 0.05, 0.03, 0.01])
    predictor = PhaseBaselinePredictor(
        {phase: dist for phase in ("powerplay", "middle", "death")}, dist
    )
    return PredictorService(
        "unused-in-tests",
        predictor=predictor,
        snapshot_provider=_FakeSnapshots(),
        event_table=EventTable.canonical(),
        metadata=_metadata(),
    )


def _espn_header():
    def event(eid, league, desc, state):
        return {
            "id": eid,
            "name": "Alpha v Beta",
            "shortName": "ALP v BET",
            "description": desc,
            "location": "Test Stadium, Testville",
            "date": "2026-12-27T14:00Z",
            "status": state,
            "summary": "Alpha need 40 off 30",
            "competitors": [
                {"displayName": "Alpha", "abbreviation": "ALP", "score": "120/3"},
                {"displayName": "Beta", "abbreviation": "BET", "score": "160/8"},
            ],
        }

    return {
        "sports": [
            {
                "leagues": [
                    {
                        "id": "1",
                        "name": "Indian Premier League",
                        "events": [event("10", "1", "IPL T20", "in")],
                    },
                    {
                        "id": "2",
                        "name": "Big Bash League",
                        "events": [event("20", "2", "BBL T20", "in")],
                    },
                ]
            }
        ]
    }


def test_parse_header_supported_t20_predictions():
    matches = parse_header(_espn_header())
    by_id = {m["id"]: m for m in matches}
    assert by_id["1:10"]["predictions_available"] is True
    assert by_id["1:10"]["competition_id"] == "ipl"
    # Milestone 8: BBL is a supported pooled competition now.
    assert by_id["2:20"]["predictions_available"] is True
    assert by_id["2:20"]["competition_id"] == "bbl"


def _player(pid, name, batting, active, runs=0, balls=0, pos=None):
    return {
        "athlete": {
            "id": pid,
            "displayName": name,
            "fullName": name,
            "battingName": batting,
        },
        "activeName": active,
        "linescores": [
            {
                "period": 2,
                "statistics": {
                    "categories": [
                        {
                            "name": "batting",
                            "stats": [
                                {"name": "runs", "value": runs},
                                {"name": "ballsFaced", "value": balls},
                                {"name": "batted", "value": 1 if pos else 0},
                                {"name": "battingPosition", "value": pos or 0},
                            ],
                        },
                        {
                            "name": "bowling",
                            "stats": [
                                {"name": "balls", "value": 18},
                                {"name": "conceded", "value": 25},
                                {"name": "wickets", "value": 1},
                                {"name": "bowled", "value": 1},
                            ],
                        },
                    ]
                },
            }
        ],
    }


def _espn_summary():
    return {
        "gameInfo": {"venue": {"fullName": "Test Stadium", "city": "Testville"}},
        "header": {
            "league": {"name": "Indian Premier League"},
            "description": "IPL T20",
            "competitions": [
                {
                    "class": {"eventType": "T20"},
                    "status": {
                        "type": {"state": "in"},
                        "summary": "Alpha need 41 off 30",
                        "period": 2,
                    },
                    "competitors": [
                        {
                            "team": {"displayName": "Alpha", "abbreviation": "ALP"},
                            "linescores": [
                                {
                                    "period": 2,
                                    "isBatting": True,
                                    "runs": 120,
                                    "wickets": 3,
                                    "overs": 15.0,
                                    "target": 161,
                                    "score": "120/3",
                                }
                            ],
                        },
                        {
                            "team": {"displayName": "Beta", "abbreviation": "BET"},
                            "linescores": [
                                {
                                    "period": 1,
                                    "isBatting": False,
                                    "runs": 160,
                                    "wickets": 8,
                                    "overs": 20.0,
                                    "score": "160/8",
                                },
                                {
                                    "period": 2,
                                    "isBatting": False,
                                    "runs": 0,
                                    "wickets": 0,
                                    "overs": 0,
                                    "score": "",
                                },
                            ],
                        },
                    ],
                }
            ],
        },
        "rosters": [
            {
                "team": {"displayName": "Alpha"},
                "roster": [
                    _player("1", "Virat Kohli", "V Kohli", "striker", 45, 30, 1),
                    _player("2", "Rohit Sharma", "RG Sharma", "non-striker", 20, 15, 2),
                ],
            },
            {
                "team": {"displayName": "Beta"},
                "roster": [
                    _player("3", "Jasprit Bumrah", "JJ Bumrah", "current bowler"),
                    _player("4", "Rashid Khan", "Rashid Khan", "previous bowler"),
                ],
            },
        ],
        "matchcards": [
            {
                "headline": "Partnerships",
                "playerDetails": [{"fowType": "*", "partnershipRuns": 65, "partnershipOvers": 7.3}],
            }
        ],
    }


def test_parse_summary_state():
    d = parse_summary(_espn_summary(), match_id="1:10")
    assert d["predictions_available"] is True
    assert d["innings"]["score"] == 120
    assert d["innings"]["target_runs"] == 161
    assert d["innings"]["legal_balls"] == 90
    assert d["striker"]["name"] == "Virat Kohli"
    assert d["current_bowler"]["name"] == "Jasprit Bumrah"
    assert d["partnership"] == {"runs": 65, "balls": 45}


def test_cricbuzz_list_and_match():
    html = (
        '<script>self.__next_f.push([1,"{\\"currentMatchesList\\":'
        '{\\"typeMatches\\":[{\\"seriesMatches\\":[{\\"seriesAdWrapper\\":'
        '{\\"matches\\":[{\\"matchInfo\\":{\\"matchId\\":99,'
        '\\"seriesName\\":\\"Indian Premier League 2027\\",'
        '\\"matchDesc\\":\\"1st Match\\",\\"matchFormat\\":\\"T20\\",'
        '\\"state\\":\\"In Progress\\",\\"status\\":\\"Alpha need 41\\",'
        '\\"team1\\":{\\"teamName\\":\\"Alpha\\",\\"teamSName\\":\\"ALP\\"},'
        '\\"team2\\":{\\"teamName\\":\\"Beta\\",\\"teamSName\\":\\"BET\\"},'
        '\\"venueInfo\\":{\\"ground\\":\\"Test Stadium\\",\\"city\\":\\"Testville\\"}},'
        '\\"matchScore\\":{\\"team1Score\\":{\\"inngs1\\":{\\"runs\\":160,'
        '\\"wickets\\":8,\\"overs\\":19.6}},\\"team2Score\\":{\\"inngs1\\":'
        '{\\"runs\\":120,\\"wickets\\":3,\\"overs\\":15.0}}}}]}}]}]}}"])</script>'
    )
    matches = parse_cricbuzz_list(html)
    assert matches[0]["id"] == "cb:99"
    assert matches[0]["predictions_available"] is True
    assert "160/8" in matches[0]["teams"][0]["score"]

    comm = {
        "miniscore": {
            "inningsId": 2,
            "batTeam": {"teamScore": 120, "teamWkts": 3},
            "overs": 15.0,
            "target": 161,
            "status": "Alpha need 41 off 30",
            "batsmanStriker": {"id": 1, "name": "Virat Kohli", "runs": 45, "balls": 30},
            "batsmanNonStriker": {"id": 2, "name": "Rohit Sharma", "runs": 20, "balls": 15},
            "bowlerStriker": {
                "id": 3,
                "name": "Jasprit Bumrah",
                "overs": 3.0,
                "runs": 25,
                "wickets": 1,
            },
            "bowlerNonStriker": {
                "id": 4,
                "name": "Rashid Khan",
                "overs": 3.0,
                "runs": 20,
                "wickets": 0,
            },
            "partnerShip": {"runs": 65, "balls": 45},
            "matchScoreDetails": {"matchFormat": "T20", "state": "In Progress"},
        },
        "matchHeader": {
            "matchId": 99,
            "matchFormat": "T20",
            "state": "In Progress",
            "status": "Alpha need 41 off 30",
            "seriesName": "Indian Premier League 2027",
            "matchDescription": "1st Match",
            "team1": {"name": "Beta", "shortName": "BET"},
            "team2": {"name": "Alpha", "shortName": "ALP"},
            "venue": {"name": "Test Stadium", "city": "Testville"},
        },
    }
    card = {
        "scoreCard": [
            {
                "inningsId": 2,
                "batTeamDetails": {
                    "batTeamName": "Alpha",
                    "batsmenData": {
                        "bat_1": {
                            "batId": 1,
                            "batName": "Virat Kohli",
                            "runs": 45,
                            "balls": 30,
                            "outDesc": "",
                        },
                        "bat_2": {
                            "batId": 2,
                            "batName": "Rohit Sharma",
                            "runs": 20,
                            "balls": 15,
                            "outDesc": "",
                        },
                    },
                },
                "bowlTeamDetails": {
                    "bowlTeamName": "Beta",
                    "bowlersData": {
                        "bowl_1": {
                            "bowlerId": 3,
                            "bowlName": "Jasprit Bumrah",
                            "overs": 3.0,
                            "runs": 25,
                            "wickets": 1,
                            "balls": 18,
                        }
                    },
                },
                "scoreDetails": {"runs": 120, "wickets": 3, "overs": 15.0},
            }
        ]
    }
    d = parse_cricbuzz_match(comm, card, match_id="cb:99")
    assert d["innings"]["target_runs"] == 161
    assert d["striker"]["name"] == "Virat Kohli"
    assert d["current_bowler"]["bowling_legal_balls"] == 18


def test_html_adapters_parse_list():
    sk = SportskeedaCrawlerAdapter(
        fetch=lambda u: (
            '<a href="/live-cricket-score/alpha-vs-beta-1st-t20-x">Alpha vs Beta LIVE</a>'
        )
    )
    assert sk.list_matches()[0]["id"].startswith("sk:")
    cx = CrexCrawlerAdapter(
        fetch=lambda u: (
            '<a href="/cricket-live-score/alp-indian-premier-league-1AB">Alpha vs Beta LIVE</a>'
        )
    )
    m = cx.list_matches()[0]
    assert m["is_ipl"] is True


def test_name_mapper():
    mapper = NameMapper(
        {
            "players": [
                {"player_id": "p1", "name": "V Kohli"},
                {"player_id": "p2", "name": "RG Sharma"},
            ],
            "venues": [{"venue_id": "v1", "name": "Test Stadium, Testville"}],
            "teams": [{"name": "Royal Challengers Bengaluru"}],
        }
    )
    assert mapper.player_id({"name": "Virat Kohli", "batting_name": "V Kohli"}) == "p1"
    assert mapper.player_id({"name": "Rohit Sharma"}) == "p2"
    assert mapper.player_id({"name": "Nobody Unknown"}) is None
    assert mapper.venue_id("Test Stadium, Testville") == "v1"
    assert mapper.team_name("Royal Challengers Bangalore") == "Royal Challengers Bengaluru"


class _FakeAdapter:
    name = "fake-unofficial"

    def __init__(self, results):
        self.results = list(results)
        self.calls = 0

    def list_matches(self):
        self.calls += 1
        result = self.results.pop(0) if len(self.results) > 1 else self.results[0]
        if isinstance(result, Exception):
            raise result
        return result

    def get_match(self, match_id):
        return self.list_matches()


def test_cache_stale_and_backoff():
    now = [1000.0]
    adapter = _FakeAdapter([[{"id": "1"}], FeedError("down")])
    svc = LiveFeedService(adapter, ttl_seconds=30, clock=lambda: now[0])
    first = svc.list_matches()
    assert first["available"] and adapter.calls == 1
    assert svc.list_matches()["data"] == [{"id": "1"}] and adapter.calls == 1
    now[0] += 31
    stale = svc.list_matches()
    assert stale["available"] and stale["feed_delayed"] is True
    assert stale["age_seconds"] >= 31


def test_unavailable_and_fallback_and_dedupe():
    bad = _FakeAdapter([FeedError("blocked")])
    good = _FakeAdapter([[{"id": "x", "teams": [{"name": "A"}, {"name": "B"}], "state": "in"}]])
    svc = LiveFeedService([bad, good], ttl_seconds=30)
    assert svc.list_matches()["available"] is True
    svc2 = LiveFeedService(_FakeAdapter([FeedError("blocked")]), ttl_seconds=30)
    assert svc2.list_matches()["available"] is False
    dup = [
        {"id": "1", "teams": [{"name": "A"}, {"name": "B"}], "state": "in"},
        {"id": "2", "teams": [{"name": "B"}, {"name": "A"}], "state": "in"},
    ]
    assert len(_dedupe_matches(dup)) == 1


def test_garbage_regression_freezes_last_good():
    good = {"id": "cb:1", "innings": {"number": 1, "score": 100, "wickets": 2, "legal_balls": 60}}
    bad = {"id": "cb:1", "innings": {"number": 1, "score": 50, "wickets": 1, "legal_balls": 30}}

    class A(_FakeAdapter):
        def get_match(self, match_id):
            self.calls += 1
            return good if self.calls == 1 else bad

    now = [0.0]
    svc = LiveFeedService(A([[]]), ttl_seconds=30, clock=lambda: now[0])
    assert svc.get_match("cb:1")["data"]["innings"]["score"] == 100
    now[0] += 31
    assert svc.get_match("cb:1")["data"]["innings"]["score"] == 100


def test_live_api_endpoints():
    detail = parse_summary(_espn_summary(), match_id="1:10")

    class A:
        name = "espncricinfo-unofficial"

        def list_matches(self):
            return parse_header(_espn_header())

        def get_match(self, match_id):
            return detail

    client = TestClient(create_app(service=_service(), live_service=LiveFeedService(A())))
    r = client.get("/api/live/matches")
    assert r.status_code == 200 and r.json()["available"] is True
    r = client.get("/api/live/matches/1:10")
    body = r.json()
    assert body["available"] is True
    # Synthetic metadata has no Kohli etc.: mapping falls back to unknown
    # priors but predictions still run for an IPL state.
    assert body["predictions"]["available"] is True
    dist = body["predictions"]["next_ball"]["distribution"]
    assert abs(sum(x["probability"] for x in dist) - 1.0) < 1e-6
    chase = body["predictions"]["simulation"]["innings"]["chase"]
    assert abs(chase["win"] + chase["tie"] + chase["loss"] - 1.0) < 1e-6
