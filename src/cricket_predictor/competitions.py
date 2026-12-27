"""Canonical men's T20 competition registry (Milestone 8).

One entry per Cricsheet download included in the pooled men's T20 model.
``competition_id`` is the stable internal key used in canonical tables,
features, model embeddings, bundle metadata, the API and live-feed mapping;
``name`` is the display name. ``archive`` is the Cricsheet JSON zip filename
under https://cricsheet.org/downloads/.

Excluded by design (see reports/milestone-8-pooled-t20.md): The Hundred
(100-ball), all women's competitions (separate model later), ODI/Test/
multi-day formats, non-official T20 internationals, and the European T20
Premier League / CSA Pro20 downloads whose archive codes could not be
verified against Cricsheet's download index.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Competition:
    competition_id: str
    name: str
    archive: str
    # Lower-case substrings used to recognise the competition in live-feed
    # series/match names. Order in COMPETITIONS matters: more specific
    # competitions are listed before generic ones.
    feed_aliases: tuple[str, ...] = ()

    @property
    def url(self) -> str:
        return f"https://cricsheet.org/downloads/{self.archive}"


COMPETITIONS: tuple[Competition, ...] = (
    Competition(
        "ipl",
        "Indian Premier League",
        "ipl_json.zip",
        ("indian premier league", "ipl"),
    ),
    Competition(
        "bbl",
        "Big Bash League",
        "bbl_json.zip",
        ("big bash league", "bbl"),
    ),
    Competition(
        "psl",
        "Pakistan Super League",
        "psl_json.zip",
        ("pakistan super league", "psl"),
    ),
    Competition(
        "cpl",
        "Caribbean Premier League",
        "cpl_json.zip",
        ("caribbean premier league", "cpl"),
    ),
    Competition(
        "sat",
        "SA20",
        "sat_json.zip",
        ("sa20",),
    ),
    Competition(
        "ilt",
        "International League T20",
        "ilt_json.zip",
        ("international league t20", "ilt20"),
    ),
    Competition(
        "mlc",
        "Major League Cricket",
        "mlc_json.zip",
        ("major league cricket", "mlc"),
    ),
    Competition(
        "lpl",
        "Lanka Premier League",
        "lpl_json.zip",
        ("lanka premier league", "lpl"),
    ),
    Competition(
        "bpl",
        "Bangladesh Premier League",
        "bpl_json.zip",
        ("bangladesh premier league", "bpl"),
    ),
    Competition(
        "ntb",
        "T20 Blast",
        "ntb_json.zip",
        ("t20 blast", "vitality blast", "natwest t20 blast"),
    ),
    Competition(
        "ssm",
        "Super Smash",
        "ssm_male_json.zip",
        ("super smash",),
    ),
    Competition(
        "ctc",
        "CSA T20 Challenge",
        "ctc_json.zip",
        ("csa t20 challenge", "csa t20", "ram slam t20"),
    ),
    Competition(
        "sma",
        "Syed Mushtaq Ali Trophy",
        "sma_json.zip",
        ("syed mushtaq ali", "smat"),
    ),
    Competition(
        "ipt",
        "Inter-Provincial Twenty20 Trophy",
        "ipt_json.zip",
        ("inter provincial twenty20", "inter provincial t20"),
    ),
    Competition(
        "mct",
        "Major Clubs T20 Tournament",
        "mct_json.zip",
        ("major clubs t20",),
    ),
    Competition(
        "msl",
        "Mzansi Super League",
        "msl_json.zip",
        ("mzansi super league",),
    ),
    Competition(
        "npl",
        "Nepal Premier League",
        "npl_json.zip",
        ("nepal premier league", "npl"),
    ),
    Competition(
        "t20i",
        "Men's T20 Internationals",
        "t20s_male_json.zip",
        (
            "t20i",
            "t20is",
            "twenty20 international",
            "t20 international",
            "men's t20 world cup",
            "mens t20 world cup",
            "icc men's t20",
            "icc mens t20",
        ),
    ),
)

COMPETITION_BY_ID: dict[str, Competition] = {c.competition_id: c for c in COMPETITIONS}
COMPETITION_IDS: tuple[str, ...] = tuple(c.competition_id for c in COMPETITIONS)

# ICC full members (as of the 2025 validation season). Used only for the
# predeclared "restricted" pooled variant: T20 internationals where both
# teams are full members, plus all leagues. Associate-nation T20Is are the
# quality-spread concern the ablation tests.
FULL_MEMBER_TEAMS: frozenset[str] = frozenset(
    {
        "Afghanistan",
        "Australia",
        "Bangladesh",
        "England",
        "India",
        "Ireland",
        "New Zealand",
        "Pakistan",
        "South Africa",
        "Sri Lanka",
        "West Indies",
        "Zimbabwe",
    }
)


def competition_name(competition_id: str) -> str:
    competition = COMPETITION_BY_ID.get(competition_id)
    return competition.name if competition else competition_id


def team_key(competition_id: str, team: str) -> str:
    """Competition-qualified team identity, e.g. ``ipl:Mumbai Indians``.

    Team names collide across competitions (franchise vs national side, or
    the same city name in two leagues), so embeddings and team priors are
    keyed by this qualified form everywhere.
    """

    return f"{competition_id}:{team}"


def split_team_key(key: str) -> tuple[str, str]:
    competition_id, _, team = key.partition(":")
    return competition_id, team


def rules_version_for(competition_id: str, season_start_year: int | None) -> str:
    """Coarse rules era per competition; only IPL eras are distinguished."""

    if competition_id == "ipl":
        if season_start_year is not None and season_start_year >= 2023:
            return "ipl-impact-player-era"
        return "ipl-pre-impact-player-era"
    return f"{competition_id}-standard"
