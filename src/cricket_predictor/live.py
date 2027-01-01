"""Live match mode: crawler feed adapter + prediction glue.

The feed source is deliberately behind a small adapter protocol
(:class:`LiveFeedAdapter`) so the unofficial ESPNcricinfo crawler used
today can be replaced by a paid provider (CricketData.org, Sportmonks)
later without touching prediction or UI layers.

Crawler notes (verified 2026-12-27 from the dev VM):

- ``hs-consumer-api.espncricinfo.com`` and ``site.api.espn.com`` return
  403 to non-browser clients.
- ``site.web.api.espn.com`` works: the personalized scoreboard header
  lists current/recent/upcoming matches across competitions, and the
  per-league ``summary`` endpoint returns full scorecard state
  (linescores, rosters with striker/non-striker/current-bowler markers,
  batting/bowling cards, venue, match class).
- This is an unofficial, undocumented source. It may break, change
  shape, or start blocking at any time, and using it sits against
  ESPN's terms; the app is personal/non-commercial and polls politely
  (shared server-side cache, at most one upstream fetch per TTL window
  regardless of visitor count, backoff on errors). Everything degrades
  to a clear "feed unavailable/delayed" state; the rest of the app is
  unaffected.

Predictions are produced for supported men's competitions, routed by
format: pooled men's T20 (Milestone 8), pooled men's ODI/List A
(Milestone 12) and pooled men's Test/first-class (Milestone 13).
Women's, 100-ball and unrecognised competitions are score-only with an
explicit reason; a model is never run outside its validated competition
set, and a format with no model in the served bundle stays score-only. Live inference only: nothing
here persists live data or tunes anything on it (2026 remains the
sealed final test).
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any, Protocol

from cricket_predictor.competitions import (
    ALL_COMPETITIONS,
    FORMAT_OVERS,
    competition_name,
    format_of,
)
from cricket_predictor.evaluation.metrics import OUTCOME_CLASSES
from cricket_predictor.logs import log_event
from cricket_predictor.simulator.particle_filter import (
    ParticleFilter,
    particle_count,
    particle_filter_enabled,
)

logger = logging.getLogger("cricket_predictor.live")

HEADER_URL = (
    "https://site.web.api.espn.com/apis/personalized/v2/scoreboard/header"
    "?sport=cricket&lang=en&region=us"
)
SUMMARY_URL = (
    "https://site.web.api.espn.com/apis/site/v2/sports/cricket/{league}/summary?event={event}"
)
USER_AGENT = "cricket-predictor-personal/0.3 (+https://cricket.sanathupadhya.com)"
_SOURCE_DISPLAY_NAMES = {
    "cricbuzz-unofficial": "Cricbuzz",
    "espncricinfo-unofficial": "ESPNcricinfo",
    "sportskeeda-unofficial": "Sportskeeda",
    "crex-unofficial": "Crex",
}


def feed_source_note(source: str) -> str:
    """Source-aware unofficial-feed note for API payloads."""
    display = _SOURCE_DISPLAY_NAMES.get(source, "an unofficial")
    article = "an unofficial" if display == "an unofficial" else f"an unofficial {display}"
    return (
        f"Live scores via {article} feed (personal use); may break or "
        "be delayed. Predictions use the format-specific men's model "
        "(T20, ODI/List A or Test/first-class) for the competition and "
        "are only shown for supported men's competitions in the served "
        "bundle."
    )


FEED_SOURCE_NOTE = feed_source_note("unofficial")

# IPL team name aliases seen in feeds vs bundle (Cricsheet) names.
TEAM_ALIASES = {
    "royal challengers bangalore": "Royal Challengers Bengaluru",
    "kings xi punjab": "Punjab Kings",
    "delhi daredevils": "Delhi Capitals",
}


class FeedError(Exception):
    """Upstream feed unavailable or unusable."""


class LiveFeedAdapter(Protocol):
    """Swappable live-feed source.

    Implementations return normalized dicts (see ``parse_header`` /
    ``parse_summary`` for the shape) and raise :class:`FeedError` on
    any upstream problem. They must not cache; caching/backoff lives in
    :class:`LiveFeedService` so every adapter inherits polite polling.
    """

    name: str

    def list_matches(self) -> list[dict[str, Any]]: ...

    def get_match(self, match_id: str) -> dict[str, Any]: ...


def _fetch_json(url: str, timeout: float = 10.0) -> Any:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8", "replace"))
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        raise FeedError(f"feed fetch failed for {url.split('?')[0]}: {exc}") from exc


class EspnCrawlerAdapter:
    """Thin client over ESPN's unofficial site.web.api endpoints.

    Implemented directly (stdlib urllib, no new dependency) rather than
    depending on an unofficial package such as ``cricdata``: the two
    endpoints we need are stable enough, and owning the parsing keeps
    breakage visible and fixable here.
    """

    name = "espncricinfo-unofficial"

    def __init__(self, fetch_json: Callable[[str], Any] | None = None) -> None:
        self._fetch = fetch_json or _fetch_json

    def list_matches(self) -> list[dict[str, Any]]:
        return parse_header(self._fetch(HEADER_URL))

    def get_match(self, match_id: str) -> dict[str, Any]:
        league_id, _, event_id = match_id.partition(":")
        if not league_id or not event_id:
            raise FeedError(f"bad live match id: {match_id!r}")
        url = SUMMARY_URL.format(league=league_id, event=event_id)
        return parse_summary(self._fetch(url), match_id=match_id)


# --- parsing -----------------------------------------------------------


def _is_ipl(competition: str, description: str = "") -> bool:
    text = f"{competition} {description}".lower()
    return "indian premier league" in text or bool(re.search(r"\bipl\b", text))


def detect_competition(competition: str, description: str = "") -> str | None:
    """Map feed series/match text to a canonical competition_id, or None.

    Women's, youth and 100-ball competitions deliberately return None
    (separate models later / out of scope); alias matching uses word
    boundaries so e.g. "IPL" does not fire inside other words. Men's
    T20 and ODI/List A competitions are both recognised; the format
    hint in the text breaks ties (e.g. Asia Cup is T20 in some years,
    ODI in others).
    """

    text = f"{competition} {description}".lower().replace("-", " ")
    # Vetoes: women's/youth/A-team/legends/100-ball are outside the
    # validated men's T20 set even when a league alias also appears.
    if re.search(
        r"\bwomen\b|\bwt20\b|\bwpl\b|\bwbbl\b|the hundred|"
        r"under 19|\bu19\b|\byouth\b|\ba team\b|\blegends?\b",
        text,
    ):
        return None
    # Asia Cup alternates formats by year.
    if "asia cup" in text:
        return "t20i" if ("t20" in text or "twenty20" in text) else "odi"
    hint = _format_hint(competition, description)
    # Named competitions beat generic multi-day descriptors ("4-day",
    # "first class"), so e.g. a "4-day" World Test Championship match
    # routes to Tests, while County Championship still routes to fc.
    generic = {"4 day", "four day", "first class", "test series", "test match", "tests"}
    candidates = [
        (entry, alias.replace("-", " "))
        for entry in ALL_COMPETITIONS
        for alias in entry.feed_aliases
    ]
    candidates.sort(
        key=lambda item: (
            0 if item[0].format == hint else 1,
            1 if item[1] in generic else 0,
            -len(item[1]),
        )
    )
    for entry, alias in candidates:
        if re.search(rf"\b{re.escape(alias)}\b", text):
            return entry.competition_id
    if hint == "TEST" and re.search(r"\btest\b", text):
        return "test"
    return None


def _format_hint(competition: str, description: str, summary: str = "") -> str:
    text = f"{competition} {description} {summary}".lower()
    if re.search(
        r"\btest\b|4-day|first-class|first class|county championship|"
        r"plunket shield|sheffield shield",
        text,
    ):
        return "TEST"
    if "t20" in text or "twenty20" in text:
        return "T20"
    if re.search(r"\bodi\b", text) or "one-day" in text or "one day" in text:
        return "ODI"
    return "unknown"


def predictions_reason(match: dict[str, Any]) -> tuple[bool, str]:
    """Whether predictions may be shown, and why not if not."""
    if match.get("state") != "in":
        return False, "Match is not in play."
    competition_id = match.get("competition_id")
    if competition_id is None and match.get("is_ipl"):
        competition_id = "ipl"
    if competition_id is None:
        return (
            False,
            "Predictions are not available for this competition yet "
            "(supported: men's T20, ODI/List A and Test/first-class "
            "competitions in the served bundle).",
        )
    feed_format = match.get("format")
    if feed_format not in (None, "", "unknown") and feed_format != format_of(competition_id):
        return (
            False,
            f"Feed format ({feed_format}) does not match the recognised "
            f"competition ({competition_name(competition_id)}); score only.",
        )
    return True, ""


def parse_header(payload: Any) -> list[dict[str, Any]]:
    """Normalize the scoreboard-header payload into match summaries."""
    matches: list[dict[str, Any]] = []
    try:
        leagues = payload["sports"][0].get("leagues", [])
    except (KeyError, IndexError, TypeError) as exc:
        raise FeedError("unexpected feed shape (header)") from exc
    for league in leagues:
        competition = str(league.get("name", ""))
        for event in league.get("events", []):
            state = str(event.get("status", ""))
            description = str(event.get("description", ""))
            match = {
                "id": f"{league.get('id')}:{event.get('id')}",
                "competition": competition,
                "description": description,
                "name": event.get("name", ""),
                "short_name": event.get("shortName", ""),
                "venue": event.get("location", ""),
                "start_time": event.get("date", ""),
                "state": state,  # pre | in | post
                "status_text": event.get("summary", ""),
                "format": _format_hint(competition, description),
                "competition_id": detect_competition(competition, description),
                "is_ipl": _is_ipl(competition, description),
                "teams": [
                    {
                        "name": c.get("displayName", ""),
                        "abbreviation": c.get("abbreviation", ""),
                        "score": c.get("score", ""),
                    }
                    for c in event.get("competitors", [])
                ],
            }
            available, reason = predictions_reason(match)
            match["predictions_available"] = available
            match["predictions_reason"] = reason
            matches.append(match)
    order = {"in": 0, "pre": 1, "post": 2}
    matches.sort(key=lambda m: (order.get(m["state"], 3), m["start_time"]))
    return matches


def _int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _overs_to_balls(overs: Any) -> int:
    """Cricket overs notation (19.4 = 19 overs 4 balls) to legal balls."""
    try:
        value = float(overs)
    except (TypeError, ValueError):
        return 0
    whole = int(value)
    balls = round((value - whole) * 10)
    return whole * 6 + min(balls, 6)  # some feeds write 19.6 for 20 overs


def _roster_stats(player: dict[str, Any], period: int) -> dict[str, Any]:
    for linescore in player.get("linescores", []):
        if _int(linescore.get("period")) != period:
            continue
        stats: dict[str, Any] = {}
        for sub in linescore.get("linescores", []):
            for category in sub.get("statistics", {}).get("categories", []):
                for stat in category.get("stats", []):
                    stats[stat.get("name")] = stat.get("value")
        return stats
    return {}


def parse_summary(payload: Any, *, match_id: str) -> dict[str, Any]:
    """Normalize a summary payload into a live match state dict."""
    try:
        header = payload["header"]
        competition = header["competitions"][0]
    except (KeyError, IndexError, TypeError) as exc:
        raise FeedError("unexpected feed shape (summary)") from exc

    league_name = str((header.get("league") or {}).get("name", ""))
    description = str(header.get("description", ""))
    match_class = competition.get("class") or {}
    event_type = str(match_class.get("eventType", ""))
    fmt = {"T20": "T20", "ODI": "ODI", "Test": "TEST"}.get(
        event_type, _format_hint(league_name, description)
    )
    status = competition.get("status") or {}
    state = str((status.get("type") or {}).get("state", ""))
    period = _int(status.get("period"), 1) or 1
    venue = ((payload.get("gameInfo") or {}).get("venue") or {}).get("fullName", "")

    teams = []
    for competitor in competition.get("competitors", []):
        team = competitor.get("team") or {}
        teams.append(
            {
                "id": str(competitor.get("id", "")),
                "name": team.get("displayName", ""),
                "abbreviation": team.get("abbreviation", ""),
                "score": competitor.get("score", ""),
                "linescores": competitor.get("linescores", []),
            }
        )

    # Current innings: the competitor whose linescore for this period is
    # marked batting; the other carries a placeholder for the period.
    batting_idx = None
    current = None
    for idx, team in enumerate(teams):
        for linescore in team["linescores"]:
            if _int(linescore.get("period")) == period and linescore.get("isBatting"):
                batting_idx = idx
                current = linescore
    innings = None
    if batting_idx is not None and current is not None:
        legal_balls = _overs_to_balls(current.get("overs"))
        target = _int(current.get("target")) or None
        innings = {
            "number": period,
            "batting_team": teams[batting_idx]["name"],
            "bowling_team": teams[1 - batting_idx]["name"] if len(teams) > 1 else "",
            "score": _int(current.get("runs")),
            "wickets": _int(current.get("wickets")),
            "overs": current.get("overs"),
            "legal_balls": legal_balls,
            "over": legal_balls // 6,
            "ball_in_over": legal_balls % 6,
            "target_runs": target,
        }

    # Rosters carry striker/non-striker/current-bowler markers and the
    # batting order (roster order) plus per-innings figures.
    players: dict[str, dict[str, Any]] = {}
    batting_order: list[dict[str, Any]] = []
    bowling_pool: list[dict[str, Any]] = []
    roles: dict[str, dict[str, Any] | None] = {
        "striker": None,
        "non_striker": None,
        "current_bowler": None,
        "previous_bowler": None,
    }
    batting_team_name = innings["batting_team"] if innings else None
    for roster in payload.get("rosters", []):
        team_name = (roster.get("team") or {}).get("displayName", "")
        for entry in roster.get("roster", []):
            athlete = entry.get("athlete") or {}
            stats = _roster_stats(entry, period)
            player = {
                "feed_id": str(athlete.get("id", "")),
                "name": athlete.get("displayName", ""),
                "batting_name": athlete.get("battingName", ""),
                "team": team_name,
                "role": entry.get("activeName", "player"),
                "runs": _int(stats.get("runs")),
                "balls_faced": _int(stats.get("ballsFaced")),
                "batting_position": _int(stats.get("battingPosition")),
                "dismissed": bool(stats.get("outs")),
                "batted": bool(stats.get("batted")),
                "bowling_legal_balls": _int(stats.get("balls")),
                "bowling_runs_conceded": _int(stats.get("conceded")),
                "bowling_wickets": _int(stats.get("wickets")),
                "bowled": bool(stats.get("bowled")),
            }
            players[player["feed_id"]] = player
            if team_name == batting_team_name:
                batting_order.append(player)
            elif batting_team_name is not None:
                bowling_pool.append(player)
            role_key = {
                "striker": "striker",
                "non-striker": "non_striker",
                "current bowler": "current_bowler",
                "previous bowler": "previous_bowler",
            }.get(player["role"])
            if role_key:
                roles[role_key] = player
    batting_order.sort(key=lambda p: p["batting_position"] or 99)

    # Partnership from the matchcards, when present (current = '*').
    partnership = {"runs": 0, "balls": 0}
    for card in payload.get("matchcards", []):
        if card.get("headline") != "Partnerships":
            continue
        for detail in card.get("playerDetails", []):
            if detail.get("fowType") == "*":
                partnership = {
                    "runs": _int(detail.get("partnershipRuns")),
                    "balls": _overs_to_balls(detail.get("partnershipOvers")),
                }

    # Completed innings from linescores (multi-day state reconstruction).
    previous_innings = []
    for past_period in range(1, period):
        for team in teams:
            for linescore in team["linescores"]:
                if _int(linescore.get("period")) == past_period and (
                    linescore.get("isBatting") or _int(linescore.get("runs"))
                ):
                    previous_innings.append(
                        {
                            "number": past_period,
                            "team": team["name"],
                            "runs": _int(linescore.get("runs")),
                            "wickets": _int(linescore.get("wickets")),
                            "legal_balls": _overs_to_balls(linescore.get("overs")),
                        }
                    )
    status_text = status.get("summary", "")
    day_match = re.search(r"day\s*(\d)", status_text, flags=re.I)
    match = {
        "id": match_id,
        "competition": league_name,
        "description": description,
        "name": header.get("name", ""),
        "short_name": header.get("shortName", ""),
        "venue": venue,
        "start_time": competition.get("date", ""),
        "state": state,
        "status_text": status.get("summary", ""),
        "format": fmt,
        "competition_id": detect_competition(league_name, description),
        "is_ipl": _is_ipl(league_name, description),
        "teams": [
            {"name": t["name"], "abbreviation": t["abbreviation"], "score": t["score"]}
            for t in teams
        ],
        "innings": innings,
        "previous_innings": previous_innings,
        "day": int(day_match.group(1)) if day_match else None,
        "striker": roles["striker"],
        "non_striker": roles["non_striker"],
        "current_bowler": roles["current_bowler"],
        "previous_bowler": roles["previous_bowler"],
        "batting_order": batting_order,
        "bowling_pool": bowling_pool,
        "partnership": partnership,
    }
    available, reason = predictions_reason(match)
    match["predictions_available"] = available
    match["predictions_reason"] = reason
    return match


# --- cache / guards ------------------------------------------------------


def _state_regressed(previous: dict[str, Any], new: dict[str, Any]) -> bool:
    """True if the new state looks like garbage vs the last good one.

    Within an innings, score/wickets/legal balls never go backwards.
    A regression means a feed glitch (or a correction); either way we
    freeze the last good state rather than predict from garbage.
    """
    prev_innings = previous.get("innings")
    new_innings = new.get("innings")
    if not prev_innings or not new_innings:
        return False
    if new_innings["number"] < prev_innings["number"]:
        return True
    if new_innings["number"] > prev_innings["number"]:
        return False
    return (
        new_innings["score"] < prev_innings["score"]
        or new_innings["wickets"] < prev_innings["wickets"]
        or new_innings["legal_balls"] < prev_innings["legal_balls"]
    )


class LiveFeedService:
    """Shared cache + backoff + stale-on-error around an adapter.

    At most one upstream fetch per key per TTL window, however many
    visitors ask. On upstream failure the last good payload is served
    with ``feed_delayed`` and its age; with nothing cached, a clear
    unavailable payload is returned instead of raising, so the Live
    screen can render its empty state and nothing else breaks.
    """

    def __init__(
        self,
        adapter: LiveFeedAdapter | list[LiveFeedAdapter],
        *,
        ttl_seconds: float = 30.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.adapters = adapter if isinstance(adapter, list) else [adapter]
        self.adapter = self.adapters[0]
        self.ttl = ttl_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._cache: dict[str, dict[str, Any]] = {}
        self._failures = 0
        self._next_attempt = 0.0
        self._last_source = self.adapter.name

    def _get(self, key: str, fetch: Callable[[], Any]) -> dict[str, Any]:
        now = self._clock()
        with self._lock:
            entry = self._cache.get(key)
            if entry and now - entry["fetched_at"] < self.ttl:
                return self._present(entry, now, delayed=False)
            if now < self._next_attempt:
                if entry:
                    return self._present(entry, now, delayed=True)
                return self._unavailable("feed temporarily unavailable (backing off)")
        try:
            value = fetch()
        except FeedError as exc:
            with self._lock:
                self._failures += 1
                failures = self._failures
                # Exponential backoff, capped: be polite to a source
                # that is blocking or down.
                backoff = min(30 * 2**failures, 600)
                self._next_attempt = self._clock() + backoff
                entry = self._cache.get(key)
            log_event(
                logger,
                # A match id comes from the visitor's URL and may simply
                # not exist; the match list has no such excuse.
                logging.ERROR if key == "matches" else logging.WARNING,
                "live.fetch_failed",
                "every live source failed; backing off",
                key=key,
                error=str(exc),
                consecutive_failures=failures,
                backoff_seconds=backoff,
                serving_stale=entry is not None,
            )
            if entry:
                return self._present(entry, self._clock(), delayed=True)
            return self._unavailable(str(exc))
        now = self._clock()
        with self._lock:
            if self._failures:
                log_event(
                    logger,
                    logging.INFO,
                    "live.recovered",
                    "live feed is answering again",
                    key=key,
                    source=self._last_source,
                    after_failures=self._failures,
                )
            self._failures = 0
            self._next_attempt = 0.0
            entry = self._cache.get(key)
            if (
                key.startswith("match:")
                and entry
                and isinstance(value, dict)
                and _state_regressed(entry["value"], value)
            ):
                log_event(
                    logger,
                    logging.WARNING,
                    "live.state_regressed",
                    "live score went backwards; serving the last good state",
                    key=key,
                    source=self._last_source,
                )
                return self._present(entry, now, delayed=True)
            entry = {"value": value, "fetched_at": now}
            self._cache[key] = entry
            return self._present(entry, now, delayed=False)

    def _present(self, entry: dict[str, Any], now: float, *, delayed: bool) -> dict[str, Any]:
        age = max(0.0, now - entry["fetched_at"])
        return {
            "available": True,
            "feed_delayed": delayed or age > self.ttl * 2,
            "age_seconds": round(age, 1),
            "fetched_at": entry["fetched_at"],
            "source": self._last_source,
            "note": feed_source_note(self._last_source),
            "data": entry["value"],
        }

    def _unavailable(self, reason: str) -> dict[str, Any]:
        return {
            "available": False,
            "feed_delayed": True,
            "age_seconds": None,
            "fetched_at": None,
            "source": self._last_source,
            "note": feed_source_note(self._last_source),
            "error": reason,
            "data": None,
        }

    def _fetch_with_fallback(
        self, adapters: list[LiveFeedAdapter], call: Callable[[LiveFeedAdapter], Any]
    ) -> Any:
        """Try adapters in configured order; first success wins.

        Fallback is exact for the match list. For a match detail the
        id namespace determines the owning source (ids differ across
        sources and there is no reliable crosswalk), so detail calls
        pass a single adapter.
        """
        errors = []
        for adapter in adapters:
            try:
                result = call(adapter)
                self._last_source = adapter.name
                return result
            except FeedError as exc:
                errors.append(f"{adapter.name}: {exc}")
                self._source_failed(adapter, exc)
        raise FeedError("; ".join(errors) or "no live sources configured")

    @staticmethod
    def _source_failed(adapter: LiveFeedAdapter, exc: FeedError) -> None:
        # Logged per source: a fallback that works would otherwise hide
        # that the preferred source is down.
        log_event(
            logger,
            logging.WARNING,
            "live.source_failed",
            "a live source failed",
            source=adapter.name,
            error=str(exc),
        )

    def _fetch_list(self) -> list[dict[str, Any]]:
        matches = _dedupe_matches(
            self._fetch_with_fallback(self.adapters, lambda a: a.list_matches())
        )
        if not matches:
            log_event(
                logger,
                logging.WARNING,
                "live.no_matches",
                "live source answered with no matches; its page format may have changed",
                source=self._last_source,
            )
        return matches

    def list_matches(self) -> dict[str, Any]:
        return self._get("matches", self._fetch_list)

    def get_match(self, match_id: str) -> dict[str, Any]:
        prefix = {"cb:": "cricbuzz", "sk:": "sportskeeda", "cx:": "crex"}
        owner = next((v for k, v in prefix.items() if match_id.startswith(k)), "espn")
        owners = [a for a in self.adapters if a.name.startswith(owner)] or self.adapters
        return self._get(f"match:{match_id}", lambda: self._detail_with_fallback(owners, match_id))

    def _detail_with_fallback(self, owners, match_id):
        detail = self._fetch_with_fallback(owners, lambda a: a.get_match(match_id))
        complete = bool(detail.get("striker") and detail.get("current_bowler"))
        if complete or not detail.get("predictions_available"):
            return detail
        # Incomplete supported-competition state: try other sources,
        # matching by team pair.
        wanted = {t["name"].lower() for t in detail.get("teams", [])}
        for adapter in self.adapters:
            if adapter in owners:
                continue
            try:
                for cand in adapter.list_matches():
                    names = {t["name"].lower() for t in cand.get("teams", [])}
                    if wanted and names & wanted:
                        alt = adapter.get_match(cand["id"])
                        if alt.get("striker") and alt.get("current_bowler"):
                            self._last_source = adapter.name
                            return alt
            except FeedError as exc:
                self._source_failed(adapter, exc)
                continue
        return detail


# --- name mapping --------------------------------------------------------


def _normalize(name: str) -> str:
    text = unicodedata.normalize("NFKD", name or "")
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^a-z ]", " ", text.lower()).split()


def _name_keys(name: str) -> set[tuple[str, str]]:
    """(surname, first-initial) keys, tolerant of initials vs full names.

    Bundle names are Cricsheet-style ("V Kohli", "SS Iyer"); feed names
    are full ("Virat Kohli") with a batting name ("V Kohli"). Surname +
    first initial bridges most of them.
    """
    tokens = _normalize(name)
    if not tokens:
        return set()
    keys = {(tokens[-1], tokens[0][0])}
    if len(tokens) > 1 and len(tokens[0]) > 1:
        # "de kock" style surnames: also key on the last two tokens.
        keys.add((" ".join(tokens[-2:]), tokens[0][0]))
    return keys


class NameMapper:
    """Maps feed player/venue/team names onto bundle identifiers."""

    def __init__(self, metadata: dict[str, Any]) -> None:
        self.metadata = metadata
        self._players_by_exact: dict[str, list[str]] = {}
        self._players_by_key: dict[tuple[str, str], list[str]] = {}
        for player in metadata.get("players", []):
            exact = " ".join(_normalize(player["name"]))
            self._players_by_exact.setdefault(exact, []).append(player["player_id"])
            for key in _name_keys(player["name"]):
                self._players_by_key.setdefault(key, []).append(player["player_id"])
        self._venues = metadata.get("venues", [])
        self._teams = {t["name"] for t in metadata.get("teams", [])}
        self._teams_by_competition = {
            entry["competition_id"]: {t["name"] for t in entry.get("teams", [])}
            for entry in metadata.get("competitions", [])
        }
        for names in self._teams_by_competition.values():
            self._teams |= names

    def player_id(self, feed_player: dict[str, Any] | None) -> str | None:
        if not feed_player:
            return None
        for candidate in (feed_player.get("batting_name"), feed_player.get("name")):
            if not candidate:
                continue
            exact = " ".join(_normalize(candidate))
            ids = self._players_by_exact.get(exact, [])
            if len(ids) == 1:
                return ids[0]
        for candidate in (feed_player.get("name"), feed_player.get("batting_name")):
            if not candidate:
                continue
            for key in _name_keys(candidate):
                ids = self._players_by_key.get(key, [])
                if len(ids) == 1:
                    return ids[0]
        return None

    def venue_id(self, feed_venue: str) -> str | None:
        if not feed_venue:
            return None
        needle = " ".join(_normalize(feed_venue))
        for venue in self._venues:
            if " ".join(_normalize(venue["name"])) == needle:
                return venue["venue_id"]
        # Fall back to the ground name before the city suffix
        # ("Eden Gardens, Kolkata" -> "Eden Gardens").
        ground = " ".join(_normalize(feed_venue.split(",")[0]))
        matches = [
            v for v in self._venues if " ".join(_normalize(v["name"])).startswith(ground) and ground
        ]
        return matches[0]["venue_id"] if len(matches) == 1 else None

    def team_name(self, feed_team: str, competition_id: str | None = None) -> str:
        known = self._teams_by_competition.get(competition_id or "", set())
        if known:
            if feed_team in known:
                return feed_team
            alias = TEAM_ALIASES.get(" ".join(_normalize(feed_team)))
            return alias if alias in known else feed_team
        if feed_team in self._teams:
            return feed_team
        alias = TEAM_ALIASES.get(" ".join(_normalize(feed_team)))
        return alias or feed_team


# --- prediction glue -----------------------------------------------------

LIVE_SIMS = int(os.environ.get("CRICKET_LIVE_SIMS", "1500"))
# 50-over simulations cost ~2.5x the balls of T20; unless the operator
# set CRICKET_LIVE_SIMS explicitly, ODI live predictions use fewer sims
# (results are cached per state, so this bounds first-load latency).
LIVE_SIMS_ODI = LIVE_SIMS if "CRICKET_LIVE_SIMS" in os.environ else min(LIVE_SIMS, 800)
# Multi-day match sims are ~2,700 balls; live Test predictions default
# to fewer sims (cached per state; ~46s for 500 from match start on
# the throttled dev VM, less mid-match), env-overridable.
LIVE_SIMS_TEST = int(os.environ.get("CRICKET_LIVE_SIMS_TEST", "250"))


# --- Particle-filter registry (Milestone 10) --------------------------------
# One filter per live match, keyed by the feed's match id. History is
# never fabricated: a match first seen mid-innings starts from the
# prior, and the filter updates only on subsequently observed,
# unambiguous state transitions between polls. Ball-by-ball history is
# not reconstructable from the feeds (Cricbuzz commentary and ESPN
# commentaries expose only the most recent ~20 deliveries, with
# ambiguous outcome codes, and no pre-ball model state), so replay
# validation numbers are an upper bound on live benefit.


class _FilterEntry:
    def __init__(self, n_particles: int, match_format: str = "T20") -> None:
        self.match_format = match_format
        self.filter = ParticleFilter(n_particles=n_particles, match_format=match_format)
        self.last_state: dict[str, Any] | None = None
        self.last_static: list[float] | None = None
        self.updated_at = time.monotonic()


_FILTER_REGISTRY: dict[str, _FilterEntry] = {}
_FILTER_LOCK = threading.Lock()
_FILTER_TTL_SECONDS = 6 * 3600
_FILTER_MAX_ENTRIES = 64


def _filter_entry(match_id: str, match_format: str = "T20") -> _FilterEntry:
    now = time.monotonic()
    with _FILTER_LOCK:
        stale = [k for k, v in _FILTER_REGISTRY.items() if now - v.updated_at > _FILTER_TTL_SECONDS]
        for key in stale:
            del _FILTER_REGISTRY[key]
        entry = _FILTER_REGISTRY.get(match_id)
        if entry is None:
            if len(_FILTER_REGISTRY) >= _FILTER_MAX_ENTRIES:
                oldest = min(_FILTER_REGISTRY, key=lambda k: _FILTER_REGISTRY[k].updated_at)
                del _FILTER_REGISTRY[oldest]
            entry = _FilterEntry(particle_count(), match_format)
            _FILTER_REGISTRY[match_id] = entry
        elif entry.match_format != match_format:
            entry = _FilterEntry(particle_count(), match_format)
            _FILTER_REGISTRY[match_id] = entry
        entry.updated_at = now
        return entry


def _infer_transition(
    previous: dict[str, Any], current: dict[str, Any]
) -> int | tuple[int, ...] | None:
    """Outcome class(es) for a single observed delivery, else ``None``.

    Only unambiguous one-delivery deltas update the filter. Multi-ball
    gaps, regressions and ambiguous extras return ``None``; history is
    never invented to fill a gap.
    """
    if current["innings_number"] != previous["innings_number"]:
        return None
    d_legal = current["legal_balls"] - previous["legal_balls"]
    d_runs = current["score"] - previous["score"]
    d_wickets = current["wickets"] - previous["wickets"]
    if d_legal == 1 and d_wickets == 0 and 0 <= d_runs <= 6:
        return OUTCOME_CLASSES.index(str(d_runs))
    if d_legal == 1 and d_wickets == 1 and d_runs == 0:
        return OUTCOME_CLASSES.index("wicket")
    if d_legal == 0 and d_wickets == 0 and d_runs == 1:
        # A wide or a no-ball with no runs off the bat.
        return (OUTCOME_CLASSES.index("wide"), OUTCOME_CLASSES.index("no_ball"))
    return None


def _update_filter(entry: _FilterEntry, current: dict[str, Any]) -> None:
    previous = entry.last_state
    if previous is None:
        return
    if current["innings_number"] > previous["innings_number"]:
        entry.filter.transition_innings()
        return
    if (
        current["innings_number"] < previous["innings_number"]
        or current["score"] < previous["score"]
        or current["wickets"] < previous["wickets"]
        or current["legal_balls"] < previous["legal_balls"]
    ):
        # Feed regression/correction: reset rather than learn from it.
        log_event(
            logger,
            logging.INFO,
            "live.filter_reset",
            "live score was corrected; match-conditions filter restarted",
            match_format=entry.match_format,
        )
        entry.filter.reset()
        return
    outcome = _infer_transition(previous, current)
    if outcome is not None and entry.last_static is not None:
        import numpy as np

        entry.filter.update(np.asarray(entry.last_static, dtype=float), outcome)


_UNMATCHED_LOGGED: set[tuple[str, ...]] = set()


def _log_unmatched_names(match: dict[str, Any], unmatched: dict[str, str]) -> None:
    """Warn once per match and set of names the bundle does not know."""
    seen = (str(match.get("id", "")), *unmatched.values())
    if not unmatched or seen in _UNMATCHED_LOGGED:
        return
    if len(_UNMATCHED_LOGGED) >= 1024:
        _UNMATCHED_LOGGED.clear()
    _UNMATCHED_LOGGED.add(seen)
    log_event(
        logger,
        logging.WARNING,
        "live.names_unmatched",
        "live names are not in the bundle; league averages are used for them",
        match_id=match.get("id"),
        competition=match.get("competition_id"),
        unmatched=unmatched,
    )


def live_predictions(
    service: Any,
    match: dict[str, Any],
    *,
    n_sims: int = LIVE_SIMS,
) -> dict[str, Any]:
    """Next-ball + simulation summary for a supported live state.

    T20/ODI: innings simulation. TEST: multi-innings win/draw/loss
    simulation from the reconstructed state (completed innings totals
    from the scorecard; overs remaining are estimated from the fitted
    lost-time distribution, never presented as known).

    Returns a dict with ``available`` False and a reason when the state
    is incomplete (e.g. between innings, striker unknown); the caller
    still serves the score. Unknown players are passed through with
    synthetic ids so the model treats them as debutants with
    league-average priors (existing service behaviour), and mapping
    coverage is reported for transparency.
    """
    innings = match.get("innings")
    if not innings or not match.get("striker") or not match.get("current_bowler"):
        return {
            "available": False,
            "reason": "Waiting for a complete live state (striker/bowler).",
        }
    competition_id_early = match.get("competition_id") or ("ipl" if match.get("is_ipl") else None)
    match_format = format_of(competition_id_early) if competition_id_early else "T20"
    if match_format != "TEST" and innings.get("number", 1) > 2:
        return {"available": False, "reason": "Super over: predictions not available."}
    if match_format == "ODI":
        n_sims = min(n_sims, LIVE_SIMS_ODI)
    if match_format == "TEST":
        n_sims = min(n_sims, LIVE_SIMS_TEST)
        if innings["wickets"] >= 10:
            return {"available": False, "reason": "Innings complete."}
    else:
        total_balls = FORMAT_OVERS[match_format] * 6
        if innings.get("target_overs"):
            total_balls = int(round(float(innings["target_overs"]) * 6))
        if innings["wickets"] >= 10 or innings["legal_balls"] >= total_balls:
            return {"available": False, "reason": "Innings complete."}
    if innings["target_runs"] and innings["score"] >= innings["target_runs"]:
        return {"available": False, "reason": "Target reached."}

    competition_id = match.get("competition_id") or ("ipl" if match.get("is_ipl") else None)
    supported = getattr(service, "supported_competitions", None)
    if competition_id is None or (supported is not None and competition_id not in supported):
        return {
            "available": False,
            "reason": "Predictions are not available for this competition in the served bundle.",
        }
    mapper = NameMapper(service.metadata)
    batting_team = mapper.team_name(innings["batting_team"], competition_id)
    bowling_team = mapper.team_name(innings["bowling_team"], competition_id)
    venue_id = mapper.venue_id(match.get("venue", ""))

    def mapped(player: dict[str, Any] | None, fallback: str) -> tuple[str, bool]:
        player_id = mapper.player_id(player)
        return (player_id, True) if player_id else (fallback, False)

    striker_id, striker_known = mapped(match["striker"], "live-unknown-striker")
    non_striker_id, non_striker_known = mapped(match.get("non_striker"), "live-unknown-non-striker")
    bowler_id, bowler_known = mapped(match["current_bowler"], "live-unknown-bowler")
    if striker_id == non_striker_id:
        non_striker_id, non_striker_known = "live-unknown-non-striker", False
    _log_unmatched_names(
        match,
        {
            role: str((match.get(role) or {}).get("name", ""))
            for role, known in (
                ("striker", striker_known),
                ("non_striker", non_striker_known),
                ("current_bowler", bowler_known),
            )
            if not known
        }
        | ({} if venue_id else {"venue": str(match.get("venue", ""))}),
    )

    order: list[str] = []
    order_known = 0
    for player in match.get("batting_order", []):
        player_id, known = mapped(player, f"live-unknown-batter-{len(order)}")
        if player_id not in order:
            order.append(player_id)
            order_known += int(known)
    for required in (striker_id, non_striker_id):
        if required not in order:
            order.append(required)
    if len(order) > 11:
        # Keep the current pair inside the simulated XI.
        tail = [pid for pid in order if pid not in (striker_id, non_striker_id)]
        order = tail[:9] + [striker_id, non_striker_id]
    # Remaining batters in feed order; pad from the bundle squad via the
    # service's own ordering if the feed order is short.
    pool: list[str] = []
    pool_known = 0
    for player in match.get("bowling_pool", []):
        player_id, known = mapped(player, f"live-unknown-bowler-{len(pool)}")
        if player_id not in pool:
            pool.append(player_id)
            pool_known += int(known)
    if bowler_id not in pool:
        pool.insert(0, bowler_id)
    # Milestone 14 XI knowledge: a full feed roster (ESPN) or a
    # completed scorecard (11 batted) means the XI is known; a partial
    # batted/bowled-only list (Cricbuzz/HTML) is an estimate, flag 0.
    batting_xi_known = len(match.get("batting_order", [])) >= 11
    bowling_xi_feed = list(pool[:11]) if len(match.get("bowling_pool", [])) >= 11 else []
    dismissed_ids = []
    for player in match.get("batting_order", []):
        if player.get("batted") or player.get("dismissed"):
            pid = mapper.player_id(player)
            if pid and pid not in (striker_id, non_striker_id):
                dismissed_ids.append(pid)
    match_date = str(match.get("start_time") or "")[:10] or None
    # The simulator needs >=5 bowlers; top up from the bundle squad.
    squad = service._squad_ids(bowling_team, competition_id)  # noqa: SLF001
    for player_id in squad:
        if len(pool) >= 6:
            break
        if player_id not in pool:
            pool.append(player_id)
    filler = 0
    while len(pool) < 5:
        pool.append(f"live-unknown-bowler-x{filler}")
        filler += 1

    innings_totals = []
    if match_format == "TEST":
        for total in match.get("previous_innings") or []:
            innings_totals.append(
                {
                    "team": mapper.team_name(total.get("team", ""), competition_id),
                    "runs": int(total.get("runs", 0)),
                    "wickets": int(total.get("wickets", 0)),
                    "legal_balls": int(total.get("legal_balls", 0)),
                }
            )
    # Milestone 14 ODI weather: fetch once here (outside the service
    # ball/sim locks; cached per venue/local date in the provider) so
    # next-ball, simulation, DP and the particle filter share identical
    # conditions. Any failure -> None -> wx_available=0 median path.
    weather = None
    if match_format == "ODI":
        fetch_weather = getattr(service, "odi_live_weather", None)
        if callable(fetch_weather):
            try:
                weather = fetch_weather(venue_id)
            except Exception:  # noqa: BLE001 - weather never breaks live
                weather = None
    weather_fields = (
        {"_weather": weather, "_weather_source": "open-meteo-forecast"} if weather else {}
    )
    state = {
        "competition": competition_id,
        "batting_team": batting_team,
        "bowling_team": bowling_team,
        "venue_id": venue_id,
        "innings_number": (
            innings["number"] if match_format == "TEST" else min(innings["number"], 2)
        ),
        "over": innings["over"],
        "ball_in_over": innings["ball_in_over"],
        "score": innings["score"],
        "wickets": innings["wickets"],
        "target_runs": innings["target_runs"],
        "innings_overs": innings.get("target_overs"),
        "innings_totals": innings_totals,
    }
    conditions = None
    latent_next: dict[str, Any] = {}
    latent_sim: dict[str, Any] = {}
    filter_entry = None
    if particle_filter_enabled(match_format):
        filter_entry = _filter_entry(
            str(match.get("id") or f"{state['batting_team']}-{state['bowling_team']}"),
            match_format,
        )
        current_state = {
            "innings_number": state["innings_number"],
            "score": state["score"],
            "wickets": state["wickets"],
            "legal_balls": innings["legal_balls"],
        }
        with _FILTER_LOCK:
            _update_filter(filter_entry, current_state)
            summary = filter_entry.filter.summary(enabled=True).to_dict()
            latent_next = {
                "_latent_factors": filter_entry.filter.particles.tolist(),
                "_latent_weights": filter_entry.filter.weights.tolist(),
                "_latent_summary": summary,
            }
            latent_sim = {
                "_latent_factors": filter_entry.filter.sample_factors(n_sims).tolist(),
                "_latent_summary": summary,
            }
        conditions = summary
    next_ball = service.next_ball(
        {
            **state,
            **weather_fields,
            **latent_next,
            "striker_id": striker_id,
            "non_striker_id": non_striker_id,
            "bowler_id": bowler_id,
            "striker_runs": match["striker"]["runs"],
            "striker_balls": match["striker"]["balls_faced"],
            "non_striker_runs": (match.get("non_striker") or {}).get("runs", 0),
            "non_striker_balls": (match.get("non_striker") or {}).get("balls_faced", 0),
            "partnership_runs": match.get("partnership", {}).get("runs", 0),
            "partnership_balls": match.get("partnership", {}).get("balls", 0),
            "batting_order": order[:11] if batting_xi_known else [],
            "bowling_xi": bowling_xi_feed,
            "dismissed_batter_ids": dismissed_ids,
            "match_date": match_date,
            "bowler_legal_balls": match["current_bowler"]["bowling_legal_balls"],
            "bowler_runs_conceded": match["current_bowler"]["bowling_runs_conceded"],
            "bowler_wickets": match["current_bowler"]["bowling_wickets"],
        }
    )
    if filter_entry is not None:
        static = next_ball.get("static_distribution") or next_ball["distribution"]
        with _FILTER_LOCK:
            filter_entry.last_static = [row["probability"] for row in static]
            filter_entry.last_state = {
                "innings_number": state["innings_number"],
                "score": state["score"],
                "wickets": state["wickets"],
                "legal_balls": innings["legal_balls"],
            }
    batter_figures = []
    for player in match.get("batting_order", []):
        if not player.get("batted"):
            continue
        pid = mapper.player_id(player)
        if pid and pid in order:
            batter_figures.append(
                {"player_id": pid, "runs": player["runs"], "balls": player["balls_faced"]}
            )
    bowler_figures = []
    for player in match.get("bowling_pool", []):
        if not player.get("bowled"):
            continue
        pid = mapper.player_id(player)
        if pid and pid in pool:
            bowler_figures.append(
                {
                    "player_id": pid,
                    "legal_balls": player["bowling_legal_balls"],
                    "runs_conceded": player["bowling_runs_conceded"],
                    "wickets": player["bowling_wickets"],
                }
            )
    previous_id = mapper.player_id(match.get("previous_bowler"))
    other_order: list[str] = []
    for player in match.get("other_batting_order", []):
        player_id, _known = mapped(player, f"live-unknown-other-batter-{len(other_order)}")
        if player_id not in other_order:
            other_order.append(player_id)
    other_pool: list[str] = []
    for player in match.get("other_bowling_pool", []):
        player_id, _known = mapped(player, f"live-unknown-other-bowler-{len(other_pool)}")
        if player_id not in other_pool:
            other_pool.append(player_id)
    simulation = service.simulate_innings(
        {
            **state,
            **weather_fields,
            "batting_order": order[:11],
            "bowling_pool": pool,
            "bowling_xi": bowling_xi_feed,
            "match_date": match_date,
            "other_batting_order": other_order[:11],
            "other_bowling_pool": other_pool,
            "striker_id": striker_id,
            "non_striker_id": non_striker_id,
            "current_bowler_id": bowler_id,
            "previous_bowler_id": previous_id if previous_id in pool else None,
            "batter_figures": batter_figures,
            "bowler_figures": bowler_figures,
            "n_sims": n_sims,
            "seed": 42,
            **latent_sim,
        }
    )
    return {
        "available": True,
        "n_sims": n_sims,
        "next_ball": next_ball,
        "simulation": simulation,
        "conditions": conditions,
        "weather": (
            {
                "available": True,
                "source": "open-meteo-forecast",
                "attribution": "Weather data by Open-Meteo.com (CC BY 4.0)",
            }
            if weather
            else {"available": False, "source": "median"}
        )
        if match_format == "ODI"
        else None,
        "mapping": {
            "striker_known": striker_known,
            "non_striker_known": non_striker_known,
            "bowler_known": bowler_known,
            "venue_known": venue_id is not None,
            "weather_known": weather is not None,
            "batting_order_known": f"{order_known}/{len(order)}",
            "xi_known": {
                "batting": batting_xi_known,
                "bowling": bool(bowling_xi_feed),
            },
            "bowling_pool_known": f"{pool_known}/{len(pool)}",
        },
    }


def live_enabled() -> bool:
    return os.environ.get("CRICKET_LIVE_ENABLED", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def make_live_service(adapter: LiveFeedAdapter | None = None) -> LiveFeedService:
    ttl = float(os.environ.get("CRICKET_LIVE_TTL_SECONDS", "30"))
    if adapter is not None:
        return LiveFeedService(adapter, ttl_seconds=max(ttl, 15.0))
    # Default order per user decision 2026-12-27:
    # cricbuzz -> espn -> sportskeeda -> crex, env-configurable.
    # Note cricbuzz/sportskeeda only answer browser-like user agents;
    # espn/crex answer an identifiable one.
    sources = os.environ.get("CRICKET_LIVE_SOURCES", "cricbuzz,espn,sportskeeda,crex")
    adapters: list[LiveFeedAdapter] = []
    for source in sources.split(","):
        source = source.strip().lower()
        if source == "espn":
            adapters.append(EspnCrawlerAdapter())
        elif source == "cricbuzz":
            adapters.append(CricbuzzCrawlerAdapter())
        elif source == "sportskeeda":
            adapters.append(SportskeedaCrawlerAdapter())
        elif source == "crex":
            adapters.append(CrexCrawlerAdapter())
        elif source:
            log_event(
                logger,
                logging.WARNING,
                "config.invalid",
                "CRICKET_LIVE_SOURCES names an unknown source; ignoring it",
                setting="CRICKET_LIVE_SOURCES",
                value=source,
            )
    return LiveFeedService(adapters or [EspnCrawlerAdapter()], ttl_seconds=max(ttl, 15.0))


# --- Cricbuzz adapter (opt-in) -------------------------------------------
#
# Verified 2026-12-27: cricbuzz.com 403s an identifiable crawler UA on
# every path tested (list page and /api/mcenter/*); with a browser-like
# UA the internal JSON endpoints answer and are excellent: miniscore
# carries striker/non-striker/current+previous bowler, partnership,
# target and recent overs; scorecard carries full batting/bowling
# cards. The match list is embedded as escaped JSON in the Next.js
# page payload (fragile to parse). Because access requires presenting
# as a browser, this adapter is opt-in via CRICKET_LIVE_SOURCES and is
# not in the default source list.

CRICBUZZ_LIST_URL = "https://www.cricbuzz.com/live-cricket-scores"
CRICBUZZ_COMM_URL = "https://www.cricbuzz.com/api/mcenter/comm/{match_id}"
CRICBUZZ_SCORECARD_URL = "https://www.cricbuzz.com/api/mcenter/scorecard/{match_id}"
CRICBUZZ_BROWSER_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120 Safari/537.36"
)


def _fetch_text(url: str, user_agent: str, timeout: float = 10.0) -> str:
    request = urllib.request.Request(
        url, headers={"User-Agent": user_agent, "Accept": "application/json,text/html,*/*"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read().decode("utf-8", "replace")
    except (urllib.error.URLError, TimeoutError) as exc:
        raise FeedError(f"feed fetch failed for {url.split('?')[0]}: {exc}") from exc


def _cb_state(state: str) -> str:
    state = (state or "").lower()
    if state in ("complete", "completed"):
        return "post"
    if state in ("preview", "upcoming", "scheduled"):
        return "pre"
    return "in"  # live, stumps, innings break, toss, rain, ...


def _cb_format(match_format: str) -> str:
    return {"T20": "T20", "ODI": "ODI", "TEST": "TEST"}.get((match_format or "").upper(), "unknown")


def _cb_score_text(team_score: dict[str, Any] | None) -> str:
    if not team_score:
        return ""
    parts = []
    for key in sorted(team_score):
        innings = team_score[key]
        parts.append(
            f"{innings.get('runs', 0)}/{innings.get('wickets', 0)} ({innings.get('overs', 0)} ov)"
        )
    return " & ".join(parts)


def parse_cricbuzz_list(html: str) -> list[dict[str, Any]]:
    """Extract currentMatchesList JSON embedded in the list page."""
    unescaped = html.replace('\\"', '"')
    marker = unescaped.find('"currentMatchesList":')
    if marker < 0:
        raise FeedError("unexpected feed shape (cricbuzz list)")
    start = unescaped.find("{", marker)
    try:
        payload, _ = json.JSONDecoder().raw_decode(unescaped[start:])
    except ValueError as exc:
        raise FeedError("unexpected feed shape (cricbuzz list)") from exc
    matches: list[dict[str, Any]] = []
    for type_matches in payload.get("typeMatches", []):
        for series in type_matches.get("seriesMatches", []):
            wrapper = series.get("seriesAdWrapper") or {}
            for entry in wrapper.get("matches", []):
                info = entry.get("matchInfo") or {}
                score = entry.get("matchScore") or {}
                competition = str(info.get("seriesName", ""))
                description = str(info.get("matchDesc", ""))
                match = {
                    "id": f"cb:{info.get('matchId')}",
                    "competition": competition,
                    "description": description,
                    "name": (
                        f"{(info.get('team1') or {}).get('teamName', '')} v "
                        f"{(info.get('team2') or {}).get('teamName', '')}"
                    ),
                    "short_name": "",
                    "venue": (info.get("venueInfo") or {}).get("ground", ""),
                    "start_time": info.get("startDate", ""),
                    "state": _cb_state(str(info.get("state", ""))),
                    "status_text": info.get("status", ""),
                    "format": _cb_format(str(info.get("matchFormat", ""))),
                    "competition_id": detect_competition(competition, description),
                    "is_ipl": _is_ipl(competition, description),
                    "teams": [
                        {
                            "name": (info.get(team) or {}).get("teamName", ""),
                            "abbreviation": (info.get(team) or {}).get("teamSName", ""),
                            "score": _cb_score_text(score.get(f"{team}Score")),
                        }
                        for team in ("team1", "team2")
                    ],
                }
                available, reason = predictions_reason(match)
                match["predictions_available"] = available
                match["predictions_reason"] = reason
                matches.append(match)
    order = {"in": 0, "pre": 1, "post": 2}
    matches.sort(key=lambda m: order.get(m["state"], 3))
    return matches


def _cb_player(raw: dict[str, Any] | None, team: str, role: str) -> dict[str, Any] | None:
    if not raw or not raw.get("id"):
        return None
    return {
        "feed_id": str(raw.get("id")),
        "name": raw.get("name", ""),
        "batting_name": raw.get("name", ""),
        "team": team,
        "role": role,
        "runs": _int(raw.get("runs")),
        "balls_faced": _int(raw.get("balls")),
        "batting_position": 0,
        "dismissed": False,
        "batted": True,
        "bowling_legal_balls": _overs_to_balls(raw.get("overs")),
        "bowling_runs_conceded": _int(raw.get("runs")),
        "bowling_wickets": _int(raw.get("wickets")),
        "bowled": bool(raw.get("overs")),
    }


def parse_cricbuzz_match(
    comm: dict[str, Any], scorecard: dict[str, Any], *, match_id: str
) -> dict[str, Any]:
    header = comm.get("matchHeader") or scorecard.get("matchHeader") or {}
    miniscore = comm.get("miniscore") or {}
    if not header:
        raise FeedError("unexpected feed shape (cricbuzz match)")
    competition = str(header.get("seriesName", ""))
    description = str(header.get("matchDescription", ""))
    team1 = header.get("team1") or {}
    team2 = header.get("team2") or {}
    venue_info = header.get("venue") or {}
    venue = venue_info.get("name", "")
    if venue_info.get("city") and venue_info["city"] not in venue:
        venue = f"{venue}, {venue_info['city']}" if venue else venue_info["city"]

    innings = None
    batting_order: list[dict[str, Any]] = []
    bowling_pool: list[dict[str, Any]] = []
    current_id = _int(miniscore.get("inningsId"))
    card = next(
        (c for c in scorecard.get("scoreCard", []) if _int(c.get("inningsId")) == current_id),
        None,
    )
    bat_team = (card or {}).get("batTeamDetails") or {}
    bowl_team = (card or {}).get("bowlTeamDetails") or {}
    batting_name = bat_team.get("batTeamName", "")
    bowling_name = bowl_team.get("bowlTeamName", "")
    if miniscore and batting_name:
        legal_balls = _overs_to_balls(miniscore.get("overs"))
        target = miniscore.get("target") or None
        innings = {
            "number": current_id if current_id else 1,
            "batting_team": batting_name,
            "bowling_team": bowling_name,
            "score": _int((miniscore.get("batTeam") or {}).get("teamScore")),
            "wickets": _int((miniscore.get("batTeam") or {}).get("teamWkts")),
            "overs": miniscore.get("overs"),
            "legal_balls": legal_balls,
            "over": legal_balls // 6,
            "ball_in_over": legal_balls % 6,
            "target_runs": _int(target) or None,
        }
    if card:
        batsmen = bat_team.get("batsmenData") or {}
        for position, key in enumerate(
            sorted(batsmen, key=lambda k: _int(k.split("_")[-1])), start=1
        ):
            raw = batsmen[key]
            batting_order.append(
                {
                    "feed_id": str(raw.get("batId", "")),
                    "name": raw.get("batName", ""),
                    "batting_name": raw.get("batShortName", raw.get("batName", "")),
                    "team": batting_name,
                    "role": "player",
                    "runs": _int(raw.get("runs")),
                    "balls_faced": _int(raw.get("balls")),
                    "batting_position": position,
                    "dismissed": bool(raw.get("outDesc")),
                    "batted": True,
                    "bowling_legal_balls": 0,
                    "bowling_runs_conceded": 0,
                    "bowling_wickets": 0,
                    "bowled": False,
                }
            )
        bowlers = bowl_team.get("bowlersData") or {}
        for key in sorted(bowlers, key=lambda k: _int(k.split("_")[-1])):
            raw = bowlers[key]
            bowling_pool.append(
                {
                    "feed_id": str(raw.get("bowlerId", "")),
                    "name": raw.get("bowlName", ""),
                    "batting_name": raw.get("bowlShortName", raw.get("bowlName", "")),
                    "team": bowling_name,
                    "role": "player",
                    "runs": 0,
                    "balls_faced": 0,
                    "batting_position": 0,
                    "dismissed": False,
                    "batted": False,
                    "bowling_legal_balls": _int(raw.get("balls"))
                    or _overs_to_balls(raw.get("overs")),
                    "bowling_runs_conceded": _int(raw.get("runs")),
                    "bowling_wickets": _int(raw.get("wickets")),
                    "bowled": True,
                }
            )

    # Completed innings + the other side's order/pool from the full
    # scorecard (multi-day state reconstruction).
    previous_innings = []
    other_batting_order: list[dict[str, Any]] = []
    other_bowling_pool: list[dict[str, Any]] = []
    for past in scorecard.get("scoreCard", []):
        past_id = _int(past.get("inningsId"))
        if not past_id or past_id >= (current_id or 1):
            continue
        past_bat = past.get("batTeamDetails") or {}
        past_details = past.get("scoreDetails") or {}
        previous_innings.append(
            {
                "number": past_id,
                "team": past_bat.get("batTeamName", ""),
                "runs": _int(past_details.get("runs")),
                "wickets": _int(past_details.get("wickets")),
                "legal_balls": _overs_to_balls(past_details.get("overs")),
            }
        )
        if past_bat.get("batTeamName") == bowling_name and not other_batting_order:
            batsmen = past_bat.get("batsmenData") or {}
            for position, key in enumerate(
                sorted(batsmen, key=lambda k: _int(k.split("_")[-1])), start=1
            ):
                raw = batsmen[key]
                other_batting_order.append(
                    {
                        "feed_id": str(raw.get("batId", "")),
                        "name": raw.get("batName", ""),
                        "batting_name": raw.get("batShortName", raw.get("batName", "")),
                        "team": bowling_name,
                        "role": "player",
                        "runs": 0,
                        "balls_faced": 0,
                        "batting_position": position,
                        "dismissed": False,
                        "batted": False,
                        "bowling_legal_balls": 0,
                        "bowling_runs_conceded": 0,
                        "bowling_wickets": 0,
                        "bowled": False,
                    }
                )
        past_bowl = past.get("bowlTeamDetails") or {}
        if past_bowl.get("bowlTeamName") == batting_name and not other_bowling_pool:
            bowlers = past_bowl.get("bowlersData") or {}
            for key in sorted(bowlers, key=lambda k: _int(k.split("_")[-1])):
                raw = bowlers[key]
                other_bowling_pool.append(
                    {
                        "feed_id": str(raw.get("bowlerId", "")),
                        "name": raw.get("bowlName", ""),
                        "batting_name": raw.get("bowlShortName", raw.get("bowlName", "")),
                        "team": batting_name,
                        "role": "player",
                        "runs": 0,
                        "balls_faced": 0,
                        "batting_position": 0,
                        "dismissed": False,
                        "batted": False,
                        "bowling_legal_balls": 0,
                        "bowling_runs_conceded": 0,
                        "bowling_wickets": 0,
                        "bowled": False,
                    }
                )
    partnership_raw = miniscore.get("partnerShip") or {}
    match = {
        "id": match_id,
        "competition": competition,
        "description": description,
        "name": f"{team1.get('name', '')} v {team2.get('name', '')}",
        "short_name": "",
        "venue": venue,
        "start_time": header.get("matchStartTimestamp", ""),
        "state": _cb_state(str(header.get("state", ""))),
        "status_text": header.get("status", ""),
        "format": _cb_format(str(header.get("matchFormat", ""))),
        "competition_id": detect_competition(competition, description),
        "is_ipl": _is_ipl(competition, description),
        "teams": [
            {
                "name": team1.get("name", ""),
                "abbreviation": team1.get("shortName", ""),
                "score": "",
            },
            {
                "name": team2.get("name", ""),
                "abbreviation": team2.get("shortName", ""),
                "score": "",
            },
        ],
        "innings": innings,
        "previous_innings": previous_innings,
        "other_batting_order": other_batting_order,
        "other_bowling_pool": other_bowling_pool,
        "striker": _cb_player(miniscore.get("batsmanStriker"), batting_name, "striker"),
        "non_striker": _cb_player(miniscore.get("batsmanNonStriker"), batting_name, "non-striker"),
        "current_bowler": _cb_player(
            miniscore.get("bowlerStriker"), bowling_name, "current bowler"
        ),
        "previous_bowler": _cb_player(
            miniscore.get("bowlerNonStriker"), bowling_name, "previous bowler"
        ),
        "batting_order": batting_order,
        "bowling_pool": bowling_pool,
        "partnership": {
            "runs": _int(partnership_raw.get("runs")),
            "balls": _int(partnership_raw.get("balls")),
        },
    }
    available, reason = predictions_reason(match)
    match["predictions_available"] = available
    match["predictions_reason"] = reason
    return match


class CricbuzzCrawlerAdapter:
    """Opt-in Cricbuzz adapter (browser-like UA; see notes above)."""

    name = "cricbuzz-unofficial"

    def __init__(self, fetch_text: Callable[[str], str] | None = None) -> None:
        self._fetch = fetch_text or (lambda url: _fetch_text(url, CRICBUZZ_BROWSER_UA))

    def _fetch_json(self, url: str) -> Any:
        try:
            return json.loads(self._fetch(url))
        except ValueError as exc:
            raise FeedError(f"cricbuzz returned non-JSON for {url}") from exc

    def list_matches(self) -> list[dict[str, Any]]:
        return parse_cricbuzz_list(self._fetch(CRICBUZZ_LIST_URL))

    def get_match(self, match_id: str) -> dict[str, Any]:
        raw_id = match_id.removeprefix("cb:")
        if not raw_id.isdigit():
            raise FeedError(f"bad cricbuzz match id: {match_id!r}")
        comm = self._fetch_json(CRICBUZZ_COMM_URL.format(match_id=raw_id))
        scorecard = self._fetch_json(CRICBUZZ_SCORECARD_URL.format(match_id=raw_id))
        return parse_cricbuzz_match(comm, scorecard, match_id=match_id)


# --- Sportskeeda / Crex: SSR HTML adapters (last-resort fallbacks) --------
# Evidence 2026-12-27: Sportskeeda returns 405 to an identifiable UA and 200
# to a browser UA; no clean JSON endpoint found. Crex homepage/detail are
# SSR HTML (200 to identifiable UA) but its crickapi JSON endpoints need
# undocumented params (400/404 bare). Both are therefore best-effort HTML
# parsers: list + score, striker/bowler only when the scorecard markup
# marks not-out batters. Incomplete state triggers fallback to next source.


def _strip_html(text: str) -> str:
    import html as _html

    text = re.sub(r"<script.*?</script>|<style.*?</style>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", _html.unescape(text))


def _slug_format(slug: str) -> str:
    s = slug.lower()
    if any(
        marker in s
        for marker in (
            "test",
            "county-championship",
            "plunket-shield",
            "sheffield-shield",
            "first-class",
            "4-day",
            "four-day",
            "major-league-tournament",
        )
    ):
        return "TEST"
    if "odi" in s or "list-a" in s or "one-day" in s:
        return "ODI"
    if "t20" in s or "indian-premier-league" in s or "ipl" in s:
        return "T20"
    return ""


def _html_match(match_id, slug, text, source):
    teams = []
    m = re.search(r"([A-Za-z][A-Za-z ]+?) vs ([A-Za-z][A-Za-z ]+?)(?:,| -|\|)", text)
    name = slug.replace("-", " ").title()
    if m:
        teams = [
            {"name": m.group(1).strip(), "abbreviation": "", "score": ""},
            {"name": m.group(2).strip(), "abbreviation": "", "score": ""},
        ]
        name = f"{m.group(1).strip()} vs {m.group(2).strip()}"
    score = re.search(r"(\d{1,3})[/-](\d{1,2})\s*\((\d{1,3}(?:\.\d)?)\s*(?:ov|overs)?\)", text)
    if score and teams:
        teams[0]["score"] = f"{score.group(1)}/{score.group(2)} ({score.group(3)} ov)"
    state = (
        "in"
        if re.search(r"\bLIVE\b|need \d+ runs|trail by|lead by", text)
        else ("post" if re.search(r"won by|Match drawn|Match tied", text) else "pre")
    )
    fmt = _slug_format(slug)
    is_ipl = "indian-premier-league" in slug or bool(re.search(r"(?<![a-z])ipl(?![a-z])", slug))
    # Slug only: page chunks contain unrelated matches/leagues and must
    # not determine (or veto) this match's competition.
    competition_id = detect_competition(slug.replace("-", " "))
    competition = competition_name(competition_id) if competition_id else ""
    avail, reason = predictions_reason(
        {"state": state, "is_ipl": is_ipl, "competition_id": competition_id, "format": fmt}
    )
    if fmt == "TEST" and avail:
        # HTML sources carry no multi-innings state; be score-only at
        # list time too, not just in the detail view.
        avail = False
        reason = "Multi-innings Test state is not available from this source; score only."
    return {
        "id": match_id,
        "competition": competition,
        "description": name,
        "name": name,
        "short_name": name,
        "venue": "",
        "start_time": "",
        "state": state,
        "status_text": (
            re.search(r"[^.]*won by[^.]*", text).group(0).strip() if "won by" in text else state
        ),
        "format": fmt,
        "competition_id": competition_id,
        "is_ipl": is_ipl,
        "teams": teams,
        "predictions_available": avail,
        "predictions_reason": reason,
        "source": source,
    }


class SportskeedaCrawlerAdapter:
    name = "sportskeeda-unofficial"

    def __init__(self, fetch=None):
        self._fetch = fetch or (lambda u: _fetch_text(u, CRICBUZZ_BROWSER_UA))

    def list_matches(self):
        page = self._fetch("https://www.sportskeeda.com/cricket")
        slugs = sorted(set(re.findall(r"/live-cricket-score/([a-z0-9-]+)", page)))
        out = []
        for slug in slugs:
            if slug == "cricket-score":
                continue
            idx = page.find(slug)
            text = _strip_html(page[max(0, idx - 2000) : idx + 3000])
            out.append(_html_match(f"sk:{slug}", slug, text, self.name))
        if not out:
            raise FeedError("sportskeeda: no matches parsed")
        return out

    def get_match(self, match_id):
        slug = match_id.removeprefix("sk:")
        page = self._fetch(f"https://www.sportskeeda.com/live-cricket-score/{slug}")
        return _html_detail(f"sk:{slug}", slug, page, self.name)


class CrexCrawlerAdapter:
    name = "crex-unofficial"

    def __init__(self, fetch=None):
        self._fetch = fetch or (lambda u: _fetch_text(u, USER_AGENT))

    def list_matches(self):
        page = self._fetch("https://crex.com/")
        slugs = sorted(set(re.findall(r"/cricket-live-score/([A-Za-z0-9-]+)", page)))
        out = []
        for slug in slugs:
            idx = page.find(slug)
            text = _strip_html(page[max(0, idx - 2000) : idx + 3000])
            out.append(_html_match(f"cx:{slug}", slug, text, self.name))
        if not out:
            raise FeedError("crex: no matches parsed")
        return out

    def get_match(self, match_id):
        slug = match_id.removeprefix("cx:")
        page = self._fetch(f"https://crex.com/cricket-live-score/{slug}")
        return _html_detail(f"cx:{slug}", slug, page, self.name)


def _html_detail(match_id, slug, page, source):
    text = _strip_html(page)
    base = _html_match(match_id, slug, text, source)
    venue = re.search(r"(?:at|Venue:?)\s+([A-Z][A-Za-z ]+(?:Stadium|Ground|Oval|Park)[^,|]*)", text)
    base["venue"] = venue.group(1).strip() if venue else ""
    score = re.search(r"(\d{1,3})[/-](\d{1,2})\s*\((\d{1,3}(?:\.\d)?)\s*(?:ov|overs)?\)", text)
    innings = None
    if score and base["teams"]:
        balls = _overs_to_balls(float(score.group(3)))
        innings = {
            "number": 1,
            "batting_team": base["teams"][0]["name"],
            "bowling_team": base["teams"][1]["name"] if len(base["teams"]) > 1 else "",
            "score": int(score.group(1)),
            "wickets": int(score.group(2)),
            "overs": float(score.group(3)),
            "legal_balls": balls,
            "over": balls // 6,
            "ball_in_over": balls % 6,
            "target_runs": None,
        }
    # Not-out batters marked with * in scorecard markup text.
    not_out = re.findall(r"([A-Z][a-z]+(?: [A-Z][a-z]+)+)\s*\*\s*(\d{1,3})\s*\((\d{1,3})\)", text)

    def _p(name, runs, balls):
        return {
            "feed_id": name,
            "name": name,
            "batting_name": name,
            "team": "",
            "role": "",
            "runs": int(runs),
            "balls_faced": int(balls),
            "batting_position": None,
            "dismissed": False,
            "batted": True,
            "bowling_legal_balls": 0,
            "bowling_runs_conceded": 0,
            "bowling_wickets": 0,
            "bowled": False,
        }

    striker = _p(*not_out[0]) if not_out else None
    non_striker = _p(*not_out[1]) if len(not_out) > 1 else None
    base.update(
        {
            "innings": innings,
            "striker": striker,
            "non_striker": non_striker,
            "current_bowler": None,
            "previous_bowler": None,
            "batting_order": [p for p in (striker, non_striker) if p],
            "bowling_pool": [],
            "partnership": {"runs": 0, "balls": 0},
        }
    )
    if base.get("format") == "TEST":
        base["predictions_available"] = False
        base["predictions_reason"] = (
            "Multi-innings Test state is not available from this source; score only."
        )
    elif base["predictions_available"] and not (striker and innings):
        base["predictions_available"] = False
        base["predictions_reason"] = "live state incomplete from this source"
    return base


def _dedupe_matches(matches):
    """Primary source wins; drop repeats of same team pair + state."""
    seen, out = set(), []
    for m in matches:
        key = (tuple(sorted(t["name"].lower() for t in m.get("teams", []))), m.get("state"))
        if key in seen and key[0]:
            continue
        seen.add(key)
        out.append(m)
    return out
