"""Download and flatten Cricsheet IPL JSON into canonical Parquet tables.

The core tables deliberately carry competition, format, gender, season and
rules-version fields from day one so later T20, ODI and Test adapters can emit
the same shape without changing downstream feature/model code.
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.request
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import polars as pl

from cricket_predictor.ingest.schemas import TABLE_SCHEMAS

CRICSHEET_IPL_JSON_URL = "https://cricsheet.org/downloads/ipl_json.zip"
IPL_ARCHIVE_NAME = "ipl_json.zip"
SOURCE_MANIFEST_NAME = "source_manifest.json"
COMPETITION = "Indian Premier League"


class DataValidationError(ValueError):
    """Raised when canonical tables fail schema or reconciliation checks."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_ipl_archive(
    destination_dir: str | Path = "data/raw",
    *,
    url: str = CRICSHEET_IPL_JSON_URL,
    manifest_path: str | Path | None = None,
    timeout_seconds: int = 60,
) -> dict[str, Any]:
    """Download the Cricsheet IPL JSON archive and write a checksum manifest.

    The archive itself is gitignored. The small JSON manifest is the only raw
    data file intended to be committed, so a checkout records exactly which
    source bytes produced a local build.
    """

    destination = Path(destination_dir)
    destination.mkdir(parents=True, exist_ok=True)
    archive_path = destination / IPL_ARCHIVE_NAME
    partial_path = destination / f"{IPL_ARCHIVE_NAME}.part"
    manifest = Path(manifest_path) if manifest_path else destination / SOURCE_MANIFEST_NAME
    manifest.parent.mkdir(parents=True, exist_ok=True)

    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "cricket-predictor/0.1 (+https://github.com/sanath-upadhya/cricket-predictor)"
        },
    )
    digest = hashlib.sha256()
    size = 0
    try:
        with (
            urllib.request.urlopen(request, timeout=timeout_seconds) as response,
            partial_path.open("wb") as handle,
        ):
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                handle.write(chunk)
                digest.update(chunk)
                size += len(chunk)
        if not zipfile.is_zipfile(partial_path):
            raise DataValidationError(f"Downloaded file from {url} is not a zip archive")
        partial_path.replace(archive_path)
    except Exception:
        partial_path.unlink(missing_ok=True)
        raise

    manifest_data: dict[str, Any] = {
        "source": "Cricsheet",
        "competition": COMPETITION,
        "format": "T20",
        "url": url,
        "archive": IPL_ARCHIVE_NAME,
        "sha256": digest.hexdigest(),
        "bytes": size,
        "downloaded_at_utc": datetime.now(UTC).isoformat(),
        "licence": "Open Data Commons Attribution License",
    }
    manifest.write_text(
        json.dumps(manifest_data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest_data


def _iter_match_documents(source: str | Path) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield ``(source_file, document)`` from a zip archive, directory or JSON file."""

    path = Path(source)
    if path.is_dir():
        for json_path in sorted(path.glob("*.json")):
            yield json_path.name, json.loads(json_path.read_text(encoding="utf-8"))
        return
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            for name in sorted(archive.namelist()):
                if name.endswith(".json"):
                    yield Path(name).name, json.loads(archive.read(name).decode("utf-8"))
        return
    if path.suffix.lower() == ".json":
        yield path.name, json.loads(path.read_text(encoding="utf-8"))
        return
    raise ValueError(f"Unsupported Cricsheet source: {path}")


def _parse_date(value: str) -> date:
    return date.fromisoformat(value)


def _season_start_year(season: str) -> int | None:
    match = re.search(r"\d{4}", season)
    return int(match.group()) if match else None


def _rules_version(season: str) -> str:
    """Coarse IPL rules era; refined only when a rule change is modelled."""

    start_year = _season_start_year(season)
    if start_year is not None and start_year >= 2023:
        return "ipl-impact-player-era"
    return "ipl-pre-impact-player-era"


def _player_id(registry: Mapping[str, str], name: str) -> str:
    try:
        return registry[name]
    except KeyError as exc:
        raise DataValidationError(
            f"Player {name!r} is missing from the Cricsheet registry"
        ) from exc


class _PlayerAccumulator:
    def __init__(self) -> None:
        self.names: Counter[str] = Counter()
        self.first_seen: date | None = None
        self.last_seen: date | None = None
        self.squad_matches: set[str] = set()
        self.striker_deliveries = 0
        self.bowler_deliveries = 0

    def observe(self, name: str, match_date: date) -> None:
        self.names[name] += 1
        self.first_seen = (
            match_date if self.first_seen is None else min(self.first_seen, match_date)
        )
        self.last_seen = match_date if self.last_seen is None else max(self.last_seen, match_date)


class _VenueAccumulator:
    def __init__(self) -> None:
        self.names: Counter[str] = Counter()
        self.cities: Counter[str] = Counter()
        self.first_seen: date | None = None
        self.last_seen: date | None = None
        self.matches = 0

    def observe(self, name: str, city: str | None, match_date: date) -> None:
        self.names[name] += 1
        if city:
            self.cities[city] += 1
        self.first_seen = (
            match_date if self.first_seen is None else min(self.first_seen, match_date)
        )
        self.last_seen = match_date if self.last_seen is None else max(self.last_seen, match_date)
        self.matches += 1


def _most_common(counter: Counter[str]) -> str | None:
    if not counter:
        return None
    return sorted(counter.items(), key=lambda item: (-item[1], item[0]))[0][0]


def build_ipl_tables(source: str | Path) -> dict[str, pl.DataFrame]:
    """Flatten a Cricsheet IPL archive into matches/deliveries/players/venues."""

    match_rows: list[dict[str, Any]] = []
    delivery_rows: list[dict[str, Any]] = []
    players: dict[str, _PlayerAccumulator] = defaultdict(_PlayerAccumulator)
    venues: dict[str, _VenueAccumulator] = defaultdict(_VenueAccumulator)

    for source_file, document in _iter_match_documents(source):
        info = document["info"]
        meta = document.get("meta", {})
        match_id = Path(source_file).stem
        season = str(info["season"])
        rules_version = _rules_version(season)
        match_format = str(info["match_type"])
        gender = str(info["gender"])
        dates = [_parse_date(value) for value in info["dates"]]
        match_date = dates[0]
        teams = list(info["teams"])
        if len(teams) != 2:
            raise DataValidationError(f"{source_file}: expected two teams, found {teams!r}")
        people_registry: Mapping[str, str] = info["registry"]["people"]
        venue_registry: Mapping[str, str] = info["registry"].get("venues", {})
        venue_name = str(info["venue"])
        venue_id = venue_registry.get(venue_name)
        if not venue_id:
            raise DataValidationError(f"{source_file}: venue {venue_name!r} has no registry ID")
        city = info.get("city")
        venues[venue_id].observe(venue_name, city, match_date)

        squad_names: list[list[str]] = []
        squad_ids: list[list[str]] = []
        for team in teams:
            names = list(info.get("players", {}).get(team, []))
            ids = [_player_id(people_registry, name) for name in names]
            squad_names.append(names)
            squad_ids.append(ids)
            for name, player_id in zip(names, ids, strict=True):
                player = players[player_id]
                player.observe(name, match_date)
                player.squad_matches.add(match_id)

        outcome = info.get("outcome", {})
        outcome_by = outcome.get("by", {}) if isinstance(outcome, dict) else {}
        player_of_match_names = list(info.get("player_of_match", []))
        event = info.get("event", {})
        toss = info.get("toss", {})
        match_rows.append(
            {
                "match_id": match_id,
                "competition": COMPETITION,
                "format": match_format,
                "gender": gender,
                "season": season,
                "rules_version": rules_version,
                "match_date": match_date,
                "dates": dates,
                "event_name": event.get("name"),
                "event_match_number": event.get("match_number"),
                "team_type": info.get("team_type"),
                "overs_per_innings": info.get("overs"),
                "balls_per_over": info.get("balls_per_over"),
                "venue_id": venue_id,
                "venue_name": venue_name,
                "city": city,
                "team_1": teams[0],
                "team_2": teams[1],
                "team_1_player_ids": squad_ids[0],
                "team_1_player_names": squad_names[0],
                "team_2_player_ids": squad_ids[1],
                "team_2_player_names": squad_names[1],
                "toss_winner": toss.get("winner"),
                "toss_decision": toss.get("decision"),
                "winner": outcome.get("winner") if isinstance(outcome, dict) else None,
                "outcome_result": outcome.get("result") if isinstance(outcome, dict) else None,
                "outcome_by_runs": outcome_by.get("runs"),
                "outcome_by_wickets": outcome_by.get("wickets"),
                "outcome_method": outcome.get("method") if isinstance(outcome, dict) else None,
                "player_of_match_ids": [
                    _player_id(people_registry, name) for name in player_of_match_names
                ],
                "player_of_match_names": player_of_match_names,
                "source_file": source_file,
                "source_data_version": meta.get("data_version"),
                "source_revision": meta.get("revision"),
            }
        )

        for innings_index, innings in enumerate(document.get("innings", []), start=1):
            batting_team = innings["team"]
            bowling_team = teams[1] if batting_team == teams[0] else teams[0]
            target = innings.get("target", {})
            score = 0
            wickets = 0
            legal_balls = 0
            delivery_index_in_innings = 0
            for over in innings.get("overs", []):
                over_index = int(over["over"])
                legal_balls_in_over = 0
                for delivery_index_in_over, delivery in enumerate(
                    over.get("deliveries", []), start=1
                ):
                    delivery_index_in_innings += 1
                    extras = delivery.get("extras", {})
                    runs = delivery["runs"]
                    wides = int(extras.get("wides", 0))
                    no_balls = int(extras.get("noballs", 0))
                    is_wide = wides > 0
                    is_no_ball = no_balls > 0
                    is_legal = not is_wide and not is_no_ball

                    striker_name = delivery["batter"]
                    non_striker_name = delivery["non_striker"]
                    bowler_name = delivery["bowler"]
                    striker_id = _player_id(people_registry, striker_name)
                    non_striker_id = _player_id(people_registry, non_striker_name)
                    bowler_id = _player_id(people_registry, bowler_name)
                    for name, player_id in (
                        (striker_name, striker_id),
                        (non_striker_name, non_striker_id),
                        (bowler_name, bowler_id),
                    ):
                        players[player_id].observe(name, match_date)
                    players[striker_id].striker_deliveries += 1
                    players[bowler_id].bowler_deliveries += 1

                    dismissal_kinds: list[str] = []
                    players_out_names: list[str] = []
                    players_out_ids: list[str] = []
                    fielder_names: list[str] = []
                    fielder_ids: list[str] = []
                    for wicket in delivery.get("wickets", []):
                        dismissal_kinds.append(wicket["kind"])
                        player_out_name = wicket["player_out"]
                        player_out_id = _player_id(people_registry, player_out_name)
                        players_out_names.append(player_out_name)
                        players_out_ids.append(player_out_id)
                        players[player_out_id].observe(player_out_name, match_date)
                        for fielder in wicket.get("fielders", []):
                            fielder_name = fielder.get("name")
                            if not fielder_name:
                                continue
                            fielder_id = _player_id(people_registry, fielder_name)
                            fielder_names.append(fielder_name)
                            fielder_ids.append(fielder_id)
                            players[fielder_id].observe(fielder_name, match_date)

                    delivery_rows.append(
                        {
                            "delivery_id": (
                                f"{match_id}:{innings_index}:{delivery_index_in_innings}"
                            ),
                            "match_id": match_id,
                            "competition": COMPETITION,
                            "format": match_format,
                            "gender": gender,
                            "season": season,
                            "rules_version": rules_version,
                            "match_date": match_date,
                            "innings_index": innings_index,
                            "innings_team": batting_team,
                            "bowling_team": bowling_team,
                            "is_super_over": bool(innings.get("super_over", False)),
                            "target_runs": target.get("runs"),
                            "target_overs": target.get("overs"),
                            "over_index": over_index,
                            "delivery_index_in_innings": delivery_index_in_innings,
                            "delivery_index_in_over": delivery_index_in_over,
                            "actual_delivery": delivery.get("actual_delivery"),
                            "legal_balls_before_in_innings": legal_balls,
                            "legal_balls_before_in_over": legal_balls_in_over,
                            "score_before": score,
                            "wickets_before": wickets,
                            "striker_id": striker_id,
                            "striker_name": striker_name,
                            "non_striker_id": non_striker_id,
                            "non_striker_name": non_striker_name,
                            "bowler_id": bowler_id,
                            "bowler_name": bowler_name,
                            "runs_batter": int(runs["batter"]),
                            "runs_extras": int(runs["extras"]),
                            "runs_total": int(runs["total"]),
                            "extras_wides": wides,
                            "extras_no_balls": no_balls,
                            "extras_byes": int(extras.get("byes", 0)),
                            "extras_leg_byes": int(extras.get("legbyes", 0)),
                            "extras_penalty": int(extras.get("penalty", 0)),
                            "is_wide": is_wide,
                            "is_no_ball": is_no_ball,
                            "is_legal_delivery": is_legal,
                            "wicket_count": len(dismissal_kinds),
                            "dismissal_kinds": dismissal_kinds,
                            "players_out_ids": players_out_ids,
                            "players_out_names": players_out_names,
                            "fielder_ids": fielder_ids,
                            "fielder_names": fielder_names,
                        }
                    )
                    score += int(runs["total"])
                    wickets += len(dismissal_kinds)
                    if is_legal:
                        legal_balls += 1
                        legal_balls_in_over += 1

    player_rows = [
        {
            "player_id": player_id,
            "display_name": _most_common(player.names),
            "name_variants": sorted(player.names),
            "batting_hand": None,
            "bowling_arm": None,
            "bowling_style": None,
            "first_seen_date": player.first_seen,
            "last_seen_date": player.last_seen,
            "matches_in_squad": len(player.squad_matches),
            "deliveries_as_striker": player.striker_deliveries,
            "deliveries_as_bowler": player.bowler_deliveries,
        }
        for player_id, player in players.items()
    ]
    venue_rows = [
        {
            "venue_id": venue_id,
            "venue_name": _most_common(venue.names),
            "name_variants": sorted(venue.names),
            "city": _most_common(venue.cities),
            "city_variants": sorted(venue.cities),
            "latitude": None,
            "longitude": None,
            "timezone": None,
            "first_seen_date": venue.first_seen,
            "last_seen_date": venue.last_seen,
            "matches": venue.matches,
        }
        for venue_id, venue in venues.items()
    ]

    tables = {
        "matches": pl.DataFrame(match_rows, schema=TABLE_SCHEMAS["matches"]).sort(
            ["match_date", "match_id"]
        ),
        "deliveries": pl.DataFrame(delivery_rows, schema=TABLE_SCHEMAS["deliveries"]).sort(
            ["match_date", "match_id", "innings_index", "delivery_index_in_innings"]
        ),
        "players": pl.DataFrame(player_rows, schema=TABLE_SCHEMAS["players"]).sort(
            ["display_name", "player_id"]
        ),
        "venues": pl.DataFrame(venue_rows, schema=TABLE_SCHEMAS["venues"]).sort(
            ["venue_name", "venue_id"]
        ),
    }
    validate_tables(tables)
    return tables


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DataValidationError(message)


def _check_unique(frame: pl.DataFrame, column: str, table: str) -> None:
    _require(
        frame[column].n_unique() == frame.height,
        f"{table}.{column} must be unique",
    )


def validate_tables(
    tables: Mapping[str, pl.DataFrame],
    *,
    expected_counts: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Validate schemas, keys, arithmetic, state progression and references."""

    _require(set(tables) == set(TABLE_SCHEMAS), f"Expected tables {sorted(TABLE_SCHEMAS)}")
    for table, schema in TABLE_SCHEMAS.items():
        frame = tables[table]
        _require(frame.columns == list(schema), f"{table} columns do not match canonical schema")
        for column, dtype in schema.items():
            _require(
                frame[column].dtype == dtype,
                f"{table}.{column} has dtype {frame[column].dtype}, expected {dtype}",
            )
        if expected_counts and table in expected_counts:
            _require(
                frame.height == expected_counts[table],
                f"{table} has {frame.height} rows, expected {expected_counts[table]}",
            )

    matches = tables["matches"]
    deliveries = tables["deliveries"]
    players = tables["players"]
    venues = tables["venues"]
    _check_unique(matches, "match_id", "matches")
    _check_unique(deliveries, "delivery_id", "deliveries")
    _check_unique(players, "player_id", "players")
    _check_unique(venues, "venue_id", "venues")

    for table, columns in {
        "matches": [
            "match_id",
            "competition",
            "format",
            "gender",
            "season",
            "match_date",
            "venue_id",
        ],
        "deliveries": [
            "delivery_id",
            "match_id",
            "competition",
            "format",
            "gender",
            "season",
            "match_date",
            "striker_id",
            "non_striker_id",
            "bowler_id",
        ],
        "players": ["player_id", "display_name"],
        "venues": ["venue_id", "venue_name"],
    }.items():
        for column in columns:
            _require(tables[table][column].null_count() == 0, f"{table}.{column} must not be null")

    _require(set(matches["competition"].unique()) == {COMPETITION}, "Unexpected competition value")
    _require(set(matches["format"].unique()) <= {"T20"}, "IPL matches must have T20 format")
    _require(set(matches["gender"].unique()) <= {"male", "female"}, "Unexpected gender value")
    _require(
        set(matches["toss_decision"].drop_nulls().unique()) <= {"bat", "field"},
        "Unexpected toss decision",
    )

    bad_runs = deliveries.filter(
        pl.col("runs_total") != pl.col("runs_batter") + pl.col("runs_extras")
    )
    _require(bad_runs.is_empty(), "runs_total must equal runs_batter + runs_extras")
    extras_sum = (
        pl.col("extras_wides")
        + pl.col("extras_no_balls")
        + pl.col("extras_byes")
        + pl.col("extras_leg_byes")
        + pl.col("extras_penalty")
    )
    _require(
        deliveries.filter(pl.col("runs_extras") != extras_sum).is_empty(),
        "runs_extras must equal the sum of extras components",
    )
    _require(
        deliveries.filter(
            pl.col("is_legal_delivery") != (~pl.col("is_wide") & ~pl.col("is_no_ball"))
        ).is_empty(),
        "is_legal_delivery is inconsistent with wide/no-ball flags",
    )
    _require(
        deliveries.filter(
            pl.col("wicket_count") != pl.col("dismissal_kinds").list.len()
        ).is_empty(),
        "wicket_count must equal the number of dismissal kinds",
    )

    match_ids = set(matches["match_id"])
    player_ids = set(players["player_id"])
    venue_ids = set(venues["venue_id"])
    _require(set(deliveries["match_id"]) <= match_ids, "Deliveries reference unknown matches")
    _require(set(matches["venue_id"]) <= venue_ids, "Matches reference unknown venues")
    for column in ["striker_id", "non_striker_id", "bowler_id"]:
        _require(set(deliveries[column]) <= player_ids, f"Deliveries reference unknown {column}")
    for column in ["players_out_ids", "fielder_ids"]:
        referenced = {
            player_id for values in deliveries[column].to_list() for player_id in (values or [])
        }
        _require(referenced <= player_ids, f"Deliveries reference unknown {column}")

    # Reconcile score/wickets/legal-ball state before every delivery. This is
    # intentionally explicit: later feature code depends on these fields being
    # strictly pre-delivery state, with no leakage from the current ball.
    state: dict[tuple[str, int], tuple[int, int, int, int]] = {}
    innings_totals: dict[tuple[str, int], dict[str, int]] = {}
    ordered = deliveries.sort(["match_id", "innings_index", "delivery_index_in_innings"])
    for row in ordered.iter_rows(named=True):
        key = (row["match_id"], row["innings_index"])
        expected_index, expected_score, expected_wickets, expected_legal = state.get(
            key, (1, 0, 0, 0)
        )
        _require(
            row["delivery_index_in_innings"] == expected_index,
            f"Non-contiguous delivery sequence for {key}",
        )
        _require(row["score_before"] == expected_score, f"Score-before mismatch for {key}")
        _require(row["wickets_before"] == expected_wickets, f"Wickets-before mismatch for {key}")
        _require(
            row["legal_balls_before_in_innings"] == expected_legal,
            f"Legal-balls-before mismatch for {key}",
        )
        state[key] = (
            expected_index + 1,
            expected_score + row["runs_total"],
            expected_wickets + row["wicket_count"],
            expected_legal + int(row["is_legal_delivery"]),
        )
        innings_totals[key] = {
            "deliveries": expected_index,
            "runs": expected_score + row["runs_total"],
            "wickets": expected_wickets + row["wicket_count"],
            "legal_balls": expected_legal + int(row["is_legal_delivery"]),
        }

    return {
        "counts": {table: frame.height for table, frame in tables.items()},
        "innings": len(innings_totals),
        "total_runs": int(deliveries["runs_total"].sum() or 0),
        "total_wickets": int(deliveries["wicket_count"].sum() or 0),
        "legal_deliveries": int(deliveries["is_legal_delivery"].sum() or 0),
        "wides": int(deliveries["is_wide"].sum() or 0),
        "no_balls": int(deliveries["is_no_ball"].sum() or 0),
    }


def write_tables(
    tables: Mapping[str, pl.DataFrame],
    output_dir: str | Path = "data/processed",
    *,
    expected_counts: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Validate and write canonical tables as Parquet plus a build report."""

    report = validate_tables(tables, expected_counts=expected_counts)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for table, frame in tables.items():
        frame.write_parquet(output / f"{table}.parquet", compression="zstd")
    (output / "build_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def source_archive_sha256(path: str | Path) -> str:
    """Return the SHA-256 of a local source archive."""

    return _sha256_file(Path(path))


def iter_table_names() -> Iterable[str]:
    return TABLE_SCHEMAS.keys()


def ensure_sequence(values: Sequence[str]) -> list[str]:
    return list(values)
