"""Download and flatten Cricsheet JSON into canonical Parquet tables.

Milestone 1 built IPL only; Milestone 8 generalises to every men's T20
competition in ``cricket_predictor.competitions`` (T20 internationals plus
17 leagues); Milestone 12 adds men's ODI/List A (ODI internationals plus
the domestic List A archives Cricsheet actually publishes -- see
``competitions.ODI_COMPETITIONS``); Milestone 13 adds men's Test
internationals and men's multi-day/first-class matches
(``competitions.TEST_COMPETITIONS``, canonical format ``TEST``,
``overs_per_innings`` 0 sentinel = no innings overs allocation). Only men's documents of the
competition's format are kept: women's, other-format and 100-ball
documents in a mixed archive are excluded and counted in the build
report. Matches appearing in more than one download are deduplicated by
Cricsheet match ID (first competition in registry order wins; a duplicate
with different teams/date is an error, not a silent merge). For ODI/List A
that ordering is what makes the broad one-day archive contribute only its
associate-international remainder (``ola``).

Inclusion rules (all formats): rain-shortened and DLS matches are kept
(their deliveries are real; the chase target/overs are known at chase
start), as are ties and no-results with deliveries. Super-over innings
are flagged ``is_super_over`` and excluded downstream from features,
training and simulation. Matches with no deliveries contribute no
training rows. ``outcome_method`` (e.g. D/L) is stored for audit only and
must never be used as a feature: it is only known after the fact.

Multi-day inclusion rules (Milestone 13): every men's Test (match_type
``Test``) and men's multi-day match (match_type ``MDM``) with deliveries
is kept, including draws, innings victories, declarations and
rain-ruined matches (their deliveries are real; lost time is handled by
the simulator's overs-budget distribution, never by dropping rows).
Declared innings are counted in the audit (``declared_innings``) but the
flag is not stored per delivery: at prediction time a declaration is a
future decision, and the feature builder infers innings context from
team order and scores only. Follow-on enforcement is likewise inferred
downstream (same team batting innings 2 and 3), because Cricsheet does
not flag it. Day/night (pink-ball) matches are not identifiable in
Cricsheet documents and are not separated.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import urllib.request
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import polars as pl

from cricket_predictor.competitions import (
    ALL_COMPETITION_BY_ID,
    COMPETITIONS,
    ODI_COMPETITIONS,
    TEST_COMPETITIONS,
    Competition,
    rules_version_for,
)
from cricket_predictor.ingest.schemas import TABLE_SCHEMAS
from cricket_predictor.logs import log_event

logger = logging.getLogger("cricket_predictor.ingest")

CRICSHEET_IPL_JSON_URL = "https://cricsheet.org/downloads/ipl_json.zip"
IPL_ARCHIVE_NAME = "ipl_json.zip"
SOURCE_MANIFEST_NAME = "source_manifest.json"
T20_MANIFEST_NAME = "t20_source_manifest.json"
T20_RAW_SUBDIR = "t20"
ODI_MANIFEST_NAME = "odi_source_manifest.json"
ODI_RAW_SUBDIR = "odi"
TEST_MANIFEST_NAME = "test_source_manifest.json"
TEST_RAW_SUBDIR = "test"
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
    except Exception as exc:
        log_event(
            logger,
            logging.ERROR,
            "ingest.download_failed",
            "archive download failed",
            url=url,
            error_type=type(exc).__name__,
            error=str(exc),
            bytes_received=size,
        )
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


def _download_archive(url: str, archive_path: Path, timeout_seconds: int = 120) -> dict[str, Any]:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = archive_path.with_suffix(archive_path.suffix + ".part")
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
    except Exception as exc:
        log_event(
            logger,
            logging.ERROR,
            "ingest.download_failed",
            "archive download failed",
            url=url,
            error_type=type(exc).__name__,
            error=str(exc),
            bytes_received=size,
        )
        partial_path.unlink(missing_ok=True)
        raise
    return {"sha256": digest.hexdigest(), "bytes": size}


def download_t20_archives(
    destination_dir: str | Path = "data/raw",
    *,
    timeout_seconds: int = 120,
) -> dict[str, Any]:
    """Download every pooled men's T20 Cricsheet archive + checksum manifest."""

    return _download_archives(
        COMPETITIONS, destination_dir, T20_RAW_SUBDIR, T20_MANIFEST_NAME, timeout_seconds
    )


def download_odi_archives(
    destination_dir: str | Path = "data/raw",
    *,
    timeout_seconds: int = 120,
) -> dict[str, Any]:
    """Download every men's ODI/List A Cricsheet archive + checksum manifest."""

    return _download_archives(
        ODI_COMPETITIONS, destination_dir, ODI_RAW_SUBDIR, ODI_MANIFEST_NAME, timeout_seconds
    )


def download_test_archives(
    destination_dir: str | Path = "data/raw",
    *,
    timeout_seconds: int = 120,
) -> dict[str, Any]:
    """Download men's Test + multi-day Cricsheet archives + manifest."""

    return _download_archives(
        TEST_COMPETITIONS, destination_dir, TEST_RAW_SUBDIR, TEST_MANIFEST_NAME, timeout_seconds
    )


def _download_archives(
    competitions: Sequence[Competition],
    destination_dir: str | Path,
    subdir: str,
    manifest_name: str,
    timeout_seconds: int,
) -> dict[str, Any]:
    """Download competition archives into ``<destination_dir>/<subdir>/``.

    Archives are gitignored; the manifest records URL, SHA-256 and size
    per competition.
    """

    destination = Path(destination_dir) / subdir
    destination.mkdir(parents=True, exist_ok=True)
    entries = []
    for competition in competitions:
        archive_path = destination / competition.archive
        result = _download_archive(competition.url, archive_path, timeout_seconds)
        entries.append(
            {
                "competition_id": competition.competition_id,
                "competition": competition.name,
                "format": competition.format,
                "gender": "male",
                "url": competition.url,
                "archive": competition.archive,
                **result,
            }
        )
        log_event(
            logger,
            logging.INFO,
            "job.progress",
            f"downloaded {competition.competition_id}: {result['bytes']} bytes",
        )
    manifest_data: dict[str, Any] = {
        "source": "Cricsheet",
        "licence": "Open Data Commons Attribution License",
        "downloaded_at_utc": datetime.now(UTC).isoformat(),
        "competitions": entries,
    }
    manifest_path = Path(destination_dir) / manifest_name
    manifest_path.write_text(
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


def _rules_version(season: str, competition_id: str = "ipl") -> str:
    return rules_version_for(competition_id, _season_start_year(season))


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-") or "unknown"


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _player_id(registry: Mapping[str, str], name: str, stats: Counter[str] | None = None) -> str:
    """Registry ID, with a deterministic slug fallback.

    A handful of older/other-competition documents name players (often
    substitute fielders) absent from the registry. Failing the whole build
    for them would lose real matches; a stable ``player:<slug>`` ID keeps
    identity consistent across matches and is counted in the build report.
    """

    player_id = registry.get(name)
    if player_id:
        return player_id
    if stats is not None:
        stats["player_registry_fallbacks"] += 1
    return f"player:{_slug(name)}"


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

    tables, _report = build_tables([("ipl", source)])
    return tables


def build_t20_tables(
    raw_dir: str | Path = "data/raw",
) -> tuple[dict[str, pl.DataFrame], dict[str, Any]]:
    """Flatten every pooled men's T20 archive under ``<raw_dir>/t20``."""

    base = Path(raw_dir) / T20_RAW_SUBDIR
    sources = [(c.competition_id, base / c.archive) for c in COMPETITIONS]
    missing = [str(path) for _cid, path in sources if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Cricsheet archives {missing}; run download-t20 first")
    return build_tables(sources)


def build_odi_tables(
    raw_dir: str | Path = "data/raw",
) -> tuple[dict[str, pl.DataFrame], dict[str, Any]]:
    """Flatten every men's ODI/List A archive under ``<raw_dir>/odi``."""

    base = Path(raw_dir) / ODI_RAW_SUBDIR
    sources = [(c.competition_id, base / c.archive) for c in ODI_COMPETITIONS]
    missing = [str(path) for _cid, path in sources if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Cricsheet archives {missing}; run download-odi first")
    return build_tables(sources)


def build_test_tables(
    raw_dir: str | Path = "data/raw",
) -> tuple[dict[str, pl.DataFrame], dict[str, Any]]:
    """Flatten men's Test + multi-day archives under ``<raw_dir>/test``."""

    base = Path(raw_dir) / TEST_RAW_SUBDIR
    sources = [(c.competition_id, base / c.archive) for c in TEST_COMPETITIONS]
    missing = [str(path) for _cid, path in sources if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Cricsheet archives {missing}; run download-test first")
    return build_tables(sources)


def build_tables(
    sources: Sequence[tuple[str, str | Path]],
    *,
    deliveries_part_dir: str | Path | None = None,
) -> tuple[dict[str, pl.DataFrame], dict[str, Any]]:
    """Flatten (competition_id, archive) sources into canonical tables.

    Men's documents of each competition's format only (Cricsheet
    ``match_type`` T20 for T20 competitions; ODI or ODM for ODI/List A,
    stored canonically as format ``ODI``; ``Test`` for Test
    internationals and ``MDM`` for multi-day/first-class, both stored
    canonically as format ``TEST``). Duplicate match IDs across
    downloads are skipped (counted); a duplicate whose teams/date
    disagree raises. Returns (tables, build report with per-competition
    audit counts).
    """

    match_rows: list[dict[str, Any]] = []
    delivery_rows: list[dict[str, Any]] = []
    delivery_chunks: list[pl.DataFrame] = []
    # Streaming mode (Milestone 13 multi-day scale): delivery chunks are
    # written as Parquet parts instead of held in memory; the returned
    # deliveries frame is empty and the caller merges the parts. Per-
    # chunk arithmetic checks run on flush; score/wickets/legal state
    # progression is by construction in the flattening loop.
    part_dir = Path(deliveries_part_dir) if deliveries_part_dir else None
    if part_dir is not None:
        part_dir.mkdir(parents=True, exist_ok=True)
    part_index = 0
    streamed_deliveries = 0
    players: dict[str, _PlayerAccumulator] = defaultdict(_PlayerAccumulator)
    venues: dict[str, _VenueAccumulator] = defaultdict(_VenueAccumulator)
    seen_matches: dict[str, tuple[str, tuple[str, ...]]] = {}
    stats: Counter[str] = Counter()
    per_competition: dict[str, Counter[str]] = defaultdict(Counter)

    def _flush_deliveries() -> None:
        nonlocal part_index, streamed_deliveries
        if delivery_rows:
            chunk = pl.DataFrame(delivery_rows, schema=TABLE_SCHEMAS["deliveries"])
            delivery_rows.clear()
            if part_dir is not None:
                bad = chunk.select(
                    (
                        (pl.col("runs_total") != pl.col("runs_batter") + pl.col("runs_extras"))
                        | (
                            pl.col("is_legal_delivery")
                            != (~pl.col("is_wide") & ~pl.col("is_no_ball"))
                        )
                        | (pl.col("wicket_count") != pl.col("dismissal_kinds").list.len())
                    ).sum()
                ).item()
                if bad:
                    raise DataValidationError(f"Delivery arithmetic check failed in chunk: {bad}")
                chunk.write_parquet(part_dir / f"part-{part_index:05d}.parquet", compression="zstd")
                part_index += 1
                streamed_deliveries += chunk.height
            else:
                delivery_chunks.append(chunk)

    documents = (
        (competition_id, source_file, document)
        for competition_id, source in sources
        for source_file, document in _iter_match_documents(source)
    )
    for competition_id, source_file, document in documents:
        competition = ALL_COMPETITION_BY_ID[competition_id]
        comp_stats = per_competition[competition_id]
        comp_stats["documents"] += 1
        info = document["info"]
        meta = document.get("meta", {})
        match_id = Path(source_file).stem
        season = str(info["season"])
        rules_version = _rules_version(season, competition_id)
        match_format = str(info["match_type"])
        gender = str(info["gender"])
        if gender != "male":
            comp_stats["excluded_gender"] += 1
            continue
        expected_types = {
            "T20": {"T20"},
            "ODI": {"ODI", "ODM"},
            "TEST": {"Test", "MDM"},
        }[competition.format]
        if match_format not in expected_types:
            comp_stats["excluded_format"] += 1
            continue
        # Canonical format is the competition's format (ODM -> ODI).
        match_format = competition.format
        overs_field = _as_int(info.get("overs"))
        if competition.format == "T20" and overs_field == 50:
            # A handful of T20I documents carry overs=50 although every
            # innings is 20 overs; normalise rather than poison total-balls
            # features. Counted here for the audit trail.
            comp_stats["overs_field_normalised_to_20"] += 1
        elif competition.format == "TEST" and overs_field is not None:
            # Multi-day documents carry no overs allocation; a value here
            # would be a different format leaking into the archive.
            comp_stats["excluded_overs"] += 1
            continue
        elif competition.format != "TEST" and overs_field not in (
            None,
            competition.overs_per_innings,
        ):
            comp_stats["excluded_overs"] += 1
            continue
        if _as_int(info.get("balls_per_over")) not in (None, 6):
            comp_stats["excluded_balls_per_over"] += 1
            continue
        dates = [_parse_date(value) for value in info["dates"]]
        match_date = dates[0]
        teams = list(info["teams"])
        if len(teams) != 2:
            raise DataValidationError(f"{source_file}: expected two teams, found {teams!r}")
        signature = (str(match_date), tuple(sorted(teams)))
        if match_id in seen_matches:
            if seen_matches[match_id] != signature:
                raise DataValidationError(
                    f"Match {match_id} appears with conflicting teams/date across downloads"
                )
            comp_stats["duplicate_matches_skipped"] += 1
            continue
        seen_matches[match_id] = signature
        comp_stats["matches"] += 1
        registry = info.get("registry", {})
        people_registry: Mapping[str, str] = registry.get("people", {})
        venue_registry: Mapping[str, str] = registry.get("venues", {})
        venue_name = str(info.get("venue") or "Unknown venue")
        city = info.get("city")
        venue_id = venue_registry.get(venue_name)
        if not venue_id:
            stats["venue_registry_fallbacks"] += 1
            venue_id = f"venue:{_slug(venue_name)}:{_slug(str(city or ''))}"
        venues[venue_id].observe(venue_name, city, match_date)

        squad_names: list[list[str]] = []
        squad_ids: list[list[str]] = []
        for team in teams:
            names = list(info.get("players", {}).get(team, []))
            ids = [_player_id(people_registry, name, stats) for name in names]
            squad_names.append(names)
            squad_ids.append(ids)
            for name, player_id in zip(names, ids, strict=True):
                player = players[player_id]
                player.observe(name, match_date)
                player.squad_matches.add(match_id)

        outcome = info.get("outcome", {})
        outcome_by = outcome.get("by", {}) if isinstance(outcome, dict) else {}
        # Audit-only counters (never features): DLS, ties, no-results,
        # super overs and shortened chases.
        if isinstance(outcome, dict) and outcome.get("method"):
            comp_stats[f"outcome_method_{outcome['method']}"] += 1
        if isinstance(outcome, dict) and outcome.get("result"):
            comp_stats[f"outcome_result_{outcome['result']}"] += 1
        innings_docs = document.get("innings", [])
        comp_stats[f"innings_count_{len(innings_docs)}"] += 1
        if any(inn.get("super_over") for inn in innings_docs):
            comp_stats["matches_with_super_over"] += 1
        for inn in innings_docs:
            if inn.get("declared"):
                comp_stats["declared_innings"] += 1
            target_overs = (inn.get("target") or {}).get("overs")
            if (
                competition.format != "TEST"
                and target_overs is not None
                and float(target_overs) < competition.overs_per_innings
            ):
                comp_stats["shortened_chase_innings"] += 1
        player_of_match_names = list(info.get("player_of_match", []))
        event = info.get("event", {})
        toss = info.get("toss", {})
        match_rows.append(
            {
                "match_id": match_id,
                "competition": competition.name,
                "competition_id": competition_id,
                "format": match_format,
                "gender": gender,
                "season": season,
                "rules_version": rules_version,
                "match_date": match_date,
                "dates": dates,
                "event_name": event.get("name"),
                "event_match_number": _as_int(event.get("match_number")),
                "team_type": info.get("team_type"),
                "overs_per_innings": competition.overs_per_innings,
                "balls_per_over": _as_int(info.get("balls_per_over")),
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
                "outcome_by_runs": _as_int(outcome_by.get("runs")),
                "outcome_by_wickets": _as_int(outcome_by.get("wickets")),
                "outcome_method": outcome.get("method") if isinstance(outcome, dict) else None,
                "player_of_match_ids": [
                    _player_id(people_registry, name, stats) for name in player_of_match_names
                ],
                "player_of_match_names": player_of_match_names,
                "source_file": source_file,
                "source_data_version": meta.get("data_version"),
                "source_revision": _as_int(meta.get("revision")),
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
                    striker_id = _player_id(people_registry, striker_name, stats)
                    non_striker_id = _player_id(people_registry, non_striker_name, stats)
                    bowler_id = _player_id(people_registry, bowler_name, stats)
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
                        player_out_id = _player_id(people_registry, player_out_name, stats)
                        players_out_names.append(player_out_name)
                        players_out_ids.append(player_out_id)
                        players[player_out_id].observe(player_out_name, match_date)
                        for fielder in wicket.get("fielders", []):
                            fielder_name = fielder.get("name")
                            if not fielder_name:
                                continue
                            fielder_id = _player_id(people_registry, fielder_name, stats)
                            fielder_names.append(fielder_name)
                            fielder_ids.append(fielder_id)
                            players[fielder_id].observe(fielder_name, match_date)

                    delivery_rows.append(
                        {
                            "delivery_id": (
                                f"{match_id}:{innings_index}:{delivery_index_in_innings}"
                            ),
                            "match_id": match_id,
                            "competition": competition.name,
                            "competition_id": competition_id,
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
                            "actual_delivery": (
                                str(delivery["actual_delivery"])
                                if delivery.get("actual_delivery") is not None
                                else None
                            ),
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
                    if len(delivery_rows) >= 25_000:
                        _flush_deliveries()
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

    _flush_deliveries()
    if part_dir is not None:
        deliveries_frame = pl.DataFrame(schema=TABLE_SCHEMAS["deliveries"])
    else:
        deliveries_frame = (
            pl.concat(delivery_chunks, how="vertical")
            if delivery_chunks
            else pl.DataFrame(schema=TABLE_SCHEMAS["deliveries"])
        )
    tables = {
        "matches": pl.DataFrame(match_rows, schema=TABLE_SCHEMAS["matches"]).sort(
            ["match_date", "match_id"]
        ),
        "deliveries": deliveries_frame.sort(
            ["match_date", "match_id", "innings_index", "delivery_index_in_innings"]
        ),
        "players": pl.DataFrame(player_rows, schema=TABLE_SCHEMAS["players"]).sort(
            ["display_name", "player_id"]
        ),
        "venues": pl.DataFrame(venue_rows, schema=TABLE_SCHEMAS["venues"]).sort(
            ["venue_name", "venue_id"]
        ),
    }
    if part_dir is None:
        validate_tables(tables)
        for row in tables["deliveries"].group_by("competition_id").len().iter_rows(named=True):
            per_competition[row["competition_id"]]["deliveries"] = row["len"]
    else:
        # Streaming mode: validate the small tables' schemas/keys; the
        # delivery parts were arithmetic-checked per chunk on flush.
        for table in ("matches", "players", "venues"):
            frame = tables[table]
            if frame.columns != list(TABLE_SCHEMAS[table]):
                raise DataValidationError(f"{table} columns do not match canonical schema")
        _check_unique(tables["matches"], "match_id", "matches")
        _check_unique(tables["players"], "player_id", "players")
        _check_unique(tables["venues"], "venue_id", "venues")
        for competition_id in per_competition:
            per_competition[competition_id]["deliveries"] = streamed_deliveries
    report: dict[str, Any] = {
        "competitions": {cid: dict(counts) for cid, counts in sorted(per_competition.items())},
        "registry_fallbacks": dict(stats),
        "duplicate_matches_skipped": sum(
            counts["duplicate_matches_skipped"] for counts in per_competition.values()
        ),
    }
    return tables, report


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
            "competition_id",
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
            "competition_id",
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

    _require(
        set(matches["competition_id"].unique()) <= set(ALL_COMPETITION_BY_ID),
        "Unexpected competition_id value",
    )
    _require(
        set(matches["format"].unique()) <= {"T20", "ODI", "TEST"},
        "Matches must have T20/ODI/TEST format",
    )
    _require(set(matches["gender"].unique()) <= {"male", "female"}, "Unexpected gender value")
    _require(
        set(matches["toss_decision"].drop_nulls().unique()) <= {"bat", "field"},
        "Unexpected toss decision",
    )

    _require(
        deliveries.select(
            (pl.col("runs_total") != pl.col("runs_batter") + pl.col("runs_extras")).sum()
        ).item()
        == 0,
        "runs_total must equal runs_batter + runs_extras",
    )
    extras_sum = (
        pl.col("extras_wides")
        + pl.col("extras_no_balls")
        + pl.col("extras_byes")
        + pl.col("extras_leg_byes")
        + pl.col("extras_penalty")
    )
    _require(
        deliveries.select((pl.col("runs_extras") != extras_sum).sum()).item() == 0,
        "runs_extras must equal the sum of extras components",
    )
    _require(
        deliveries.select(
            (pl.col("is_legal_delivery") != (~pl.col("is_wide") & ~pl.col("is_no_ball"))).sum()
        ).item()
        == 0,
        "is_legal_delivery is inconsistent with wide/no-ball flags",
    )
    _require(
        deliveries.select(
            (pl.col("wicket_count") != pl.col("dismissal_kinds").list.len()).sum()
        ).item()
        == 0,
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
        referenced = set(
            deliveries.select(pl.col(column).explode().drop_nulls().unique())[column].to_list()
        )
        _require(referenced <= player_ids, f"Deliveries reference unknown {column}")

    # Reconcile score/wickets/legal-ball state before every delivery. This is
    # intentionally explicit: later feature code depends on these fields being
    # strictly pre-delivery state, with no leakage from the current ball.
    state: dict[tuple[str, int], tuple[int, int, int, int]] = {}
    innings_totals: dict[tuple[str, int], dict[str, int]] = {}
    ordered = deliveries.select(
        [
            "match_id",
            "innings_index",
            "delivery_index_in_innings",
            "score_before",
            "wickets_before",
            "legal_balls_before_in_innings",
            "runs_total",
            "wicket_count",
            "is_legal_delivery",
        ]
    ).sort(["match_id", "innings_index", "delivery_index_in_innings"])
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
    extra_report: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and write canonical tables as Parquet plus a build report."""

    report = validate_tables(tables, expected_counts=expected_counts)
    if extra_report:
        report = {**report, **dict(extra_report)}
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


def write_test_tables(
    raw_dir: str | Path = "data/raw",
    output_dir: str | Path = "data/processed-test",
) -> dict[str, Any]:
    """Streaming men's Test/first-class build (Milestone 13).

    The combined archives hold ~5.6M deliveries; holding both in one
    frame (plus sort/validation copies) exceeds VM memory, so each
    archive is built and validated separately, deliveries are written
    as parts and merged with a lazy sink, and players/venues are
    merged by ID. Delivery row order in the merged file is archive
    order (Test then first-class); every downstream consumer sorts by
    match/innings/delivery where order matters.
    """
    import shutil

    base = Path(raw_dir) / TEST_RAW_SUBDIR
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    parts_dir = output / ".deliveries_parts"
    if parts_dir.exists():
        shutil.rmtree(parts_dir)
    parts_dir.mkdir(parents=True)
    matches_frames: list[pl.DataFrame] = []
    players_frames: list[pl.DataFrame] = []
    venues_frames: list[pl.DataFrame] = []
    reports: dict[str, Any] = {}
    part_paths: list[Path] = []
    try:
        for competition in TEST_COMPETITIONS:
            archive = base / competition.archive
            if not archive.is_file():
                raise FileNotFoundError(
                    f"Missing Cricsheet archive {archive}; run download-test first"
                )
            comp_parts = parts_dir / competition.competition_id
            tables, report = build_tables(
                [(competition.competition_id, archive)],
                deliveries_part_dir=comp_parts,
            )
            reports[competition.competition_id] = report
            part_paths.extend(sorted(comp_parts.glob("part-*.parquet")))
            matches_frames.append(tables["matches"])
            players_frames.append(tables["players"])
            venues_frames.append(tables["venues"])
            del tables
        matches = pl.concat(matches_frames).sort(["match_date", "match_id"])
        if matches["match_id"].n_unique() != matches.height:
            raise DataValidationError("Duplicate match_id across Test/first-class archives")
        players = (
            pl.concat(players_frames)
            .group_by("player_id")
            .agg(
                pl.col("display_name").first(),
                pl.col("name_variants").explode().unique().alias("name_variants"),
                pl.col("batting_hand").first(),
                pl.col("bowling_arm").first(),
                pl.col("bowling_style").first(),
                pl.col("first_seen_date").min(),
                pl.col("last_seen_date").max(),
                pl.col("matches_in_squad").sum(),
                pl.col("deliveries_as_striker").sum(),
                pl.col("deliveries_as_bowler").sum(),
            )
            .sort(["display_name", "player_id"])
        )
        venues = (
            pl.concat(venues_frames)
            .group_by("venue_id")
            .agg(
                pl.col("venue_name").first(),
                pl.col("name_variants").explode().unique().alias("name_variants"),
                pl.col("city").first(),
                pl.col("city_variants").explode().unique().alias("city_variants"),
                pl.col("latitude").first(),
                pl.col("longitude").first(),
                pl.col("timezone").first(),
                pl.col("first_seen_date").min(),
                pl.col("last_seen_date").max(),
                pl.col("matches").sum(),
            )
            .sort(["venue_name", "venue_id"])
        )
        matches.write_parquet(output / "matches.parquet", compression="zstd")
        players.write_parquet(output / "players.parquet", compression="zstd")
        venues.write_parquet(output / "venues.parquet", compression="zstd")
        pl.scan_parquet([str(path) for path in part_paths]).sink_parquet(
            output / "deliveries.parquet", compression="zstd"
        )
        deliveries_count = (
            pl.scan_parquet(str(output / "deliveries.parquet")).select(pl.len()).collect().item()
        )
    finally:
        shutil.rmtree(parts_dir, ignore_errors=True)
    report = {
        "counts": {
            "matches": matches.height,
            "deliveries": int(deliveries_count),
            "players": players.height,
            "venues": venues.height,
        },
        "competitions": {cid: rep["competitions"].get(cid, {}) for cid, rep in reports.items()},
        "registry_fallbacks": {
            cid: rep.get("registry_fallbacks", {}) for cid, rep in reports.items()
        },
        "duplicate_matches_skipped": sum(
            rep.get("duplicate_matches_skipped", 0) for rep in reports.values()
        ),
    }
    (output / "build_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report
