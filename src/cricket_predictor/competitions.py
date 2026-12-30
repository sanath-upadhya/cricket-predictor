"""Canonical men's competition registry (Milestones 8, 12 and 13).

One entry per Cricsheet download included in the pooled men's T20 model.
``competition_id`` is the stable internal key used in canonical tables,
features, model embeddings, bundle metadata, the API and live-feed mapping;
``name`` is the display name. ``archive`` is the Cricsheet JSON zip filename
under https://cricsheet.org/downloads/.

Excluded by design (see reports/milestone-8-pooled-t20.md): The Hundred
(100-ball), all women's competitions (separate model later), non-official
T20 internationals, and the European T20 Premier League / CSA Pro20
downloads whose archive codes could not be verified against Cricsheet's
download index.

Milestone 12 adds men's ODI/List A (``ODI_COMPETITIONS``). Cricsheet
coverage verified against its download index on 2026-12-28: men's ODIs
(``odis_male_json.zip``, 2,660 matches) and men's one-day matches
(``odms_male_json.zip``, 1,740), the latter containing exactly four named
domestic archives -- England One-Day Cup (``rlc``, 887), Australia
One-Day Cup/Marsh Cup (``odc``, 127), Sri Lanka Major Clubs Limited Over
(``mcl``, 160) and Ireland Inter-Provincial Limited Over Cup (``ipo``,
90) -- plus 476 associate-nation List A internationals (World Cricket
League / Challenge League / ACC events), bucketed as ``ola``. There is
no Cricsheet archive for the Vijay Hazare Trophy, Ford Trophy, CSA
One-Day Cup or Super50; those competitions are absent, not assumed.

Milestone 13 adds men's Test / first-class (``TEST_COMPETITIONS``):
Cricsheet men's Tests (``tests_male_json.zip``, 909 matches, 16 further
matches withheld under Cricsheet's Afghanistan policy) and men's
multi-day matches (``mdms_male_json.zip``, 2,263 matches: County
Championship, Plunket Shield, Sheffield Shield, Sri Lanka Major League
Tournament, ICC Intercontinental Cup). Both buckets carry canonical
format ``TEST``; there is no fixed overs-per-innings, so
``overs_per_innings``/``max_bowler_overs`` are 0 sentinels (unlimited)
and the scheduled length is in days (``scheduled_days``: 5 for Tests,
4 for first-class; individual exceptions such as 4-day Tests or 5-day
county finals are not identifiable from Cricsheet and are documented as
an assumption in reports/milestone-13-mens-test.md).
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
    # "T20" (20 overs), "ODI" (50 overs, incl. domestic List A) or
    # "TEST" (multi-day; no fixed innings length).
    format: str = "T20"
    # Scheduled match length in days for multi-day formats (0 otherwise).
    scheduled_days: int = 0

    @property
    def overs_per_innings(self) -> int:
        # 0 is the multi-day sentinel: innings end at 10 wickets or a
        # declaration, never at an overs allocation.
        return {"ODI": 50, "TEST": 0}.get(self.format, 20)

    @property
    def max_bowler_overs(self) -> int:
        # 0 = unlimited (multi-day).
        return {"ODI": 10, "TEST": 0}.get(self.format, 4)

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

# Men's ODI / List A registry (Milestone 12). Ingest order matters for
# de-duplication: ODI internationals first, then the named domestic
# archives, then the broader one-day archive as the ``ola`` remainder
# (its domestic matches duplicate the named archives and are dropped by
# match-id de-duplication, keeping the named competition).
ODI_COMPETITIONS: tuple[Competition, ...] = (
    Competition(
        "odi",
        "Men's ODI Internationals",
        "odis_male_json.zip",
        (
            "odi",
            "odis",
            "one day international",
            "one-day international",
            "icc men's cricket world cup",
            "icc mens cricket world cup",
            "cricket world cup league",
            "icc champions trophy",
            "asia cup",
        ),
        format="ODI",
    ),
    Competition(
        "rlc",
        "One-Day Cup (England)",
        "rlc_male_json.zip",
        ("royal london one-day cup", "one-day cup", "one day cup"),
        format="ODI",
    ),
    Competition(
        "odc",
        "One-Day Cup (Australia)",
        "odc_male_json.zip",
        ("marsh cup", "one-day cup (australia)"),
        format="ODI",
    ),
    Competition(
        "mcl",
        "Major Clubs Limited Over Tournament",
        "mcl_male_json.zip",
        ("major clubs limited over",),
        format="ODI",
    ),
    Competition(
        "ipo",
        "Inter-Provincial Limited Over Cup",
        "ipo_male_json.zip",
        ("inter-provincial limited over", "inter provincial limited over"),
        format="ODI",
    ),
    Competition(
        "ola",
        "Other List A Internationals",
        "odms_male_json.zip",
        (
            "world cricket league",
            "cwc challenge league",
            "challenge league",
            "acc premier cup",
            "acc trophy",
        ),
        format="ODI",
    ),
)

ODI_COMPETITION_BY_ID: dict[str, Competition] = {c.competition_id: c for c in ODI_COMPETITIONS}
ODI_COMPETITION_IDS: tuple[str, ...] = tuple(c.competition_id for c in ODI_COMPETITIONS)

# Men's Test / first-class registry (Milestone 13). Ingest order: Test
# internationals first, then the multi-day archive (the archives do not
# overlap by match ID; de-duplication is a safety net). Feed aliases are
# deliberately specific: a bare "test" appears in series names for other
# formats' warm-ups and in "test championship" branding, so recognition
# requires a championship/series marker or an explicit first-class
# competition name; the live format hint breaks remaining ties.
TEST_COMPETITIONS: tuple[Competition, ...] = (
    Competition(
        "test",
        "Men's Test Internationals",
        "tests_male_json.zip",
        (
            "world test championship",
            "test championship",
            "ashes",
            "border gavaskar trophy",
            "basil d'oliveira trophy",
            "basil doliveira trophy",
            "wisden trophy",
            "frank worrell trophy",
            "trans tasman trophy",
            "southern cross trophy",
            "anthony de mello trophy",
            "pataudi trophy",
            "sobers tissera trophy",
            "warne muralitharan trophy",
            "test series",
            "test match",
            "tests",
        ),
        format="TEST",
        scheduled_days=5,
    ),
    Competition(
        "fc",
        "Men's First-Class (Multi-Day)",
        "mdms_male_json.zip",
        (
            "county championship",
            "plunket shield",
            "sheffield shield",
            "major league tournament",
            "intercontinental cup",
            "bob willis trophy",
            "first class",
            "first-class",
            "4-day",
            "four-day",
        ),
        format="TEST",
        scheduled_days=4,
    ),
)

TEST_COMPETITION_BY_ID: dict[str, Competition] = {c.competition_id: c for c in TEST_COMPETITIONS}
TEST_COMPETITION_IDS: tuple[str, ...] = tuple(c.competition_id for c in TEST_COMPETITIONS)

ALL_COMPETITIONS: tuple[Competition, ...] = COMPETITIONS + ODI_COMPETITIONS + TEST_COMPETITIONS
ALL_COMPETITION_BY_ID: dict[str, Competition] = {c.competition_id: c for c in ALL_COMPETITIONS}

# Scheduled overs per innings / bowler cap by format; 0 = unlimited
# (multi-day sentinel, see Competition.overs_per_innings).
FORMAT_OVERS: dict[str, int] = {"T20": 20, "ODI": 50, "TEST": 0}
FORMAT_MAX_BOWLER_OVERS: dict[str, int] = {"T20": 4, "ODI": 10, "TEST": 0}
FORMAT_PHASES: dict[str, tuple[str, ...]] = {
    "T20": ("powerplay", "middle", "death"),
    "ODI": ("powerplay", "consolidation", "middle", "death"),
    # Multi-day phases are ball-age windows within the innings: a new
    # ball is available every 80 overs, so phase cycles with period 80.
    "TEST": ("new_ball", "middle", "old_ball"),
}
ALL_PHASES: tuple[str, ...] = (
    "powerplay",
    "consolidation",
    "middle",
    "death",
    "new_ball",
    "old_ball",
)

# Multi-day match budget assumptions (Milestone 13): 90 overs scheduled
# per day is the Test playing-conditions standard (first-class varies
# 96-104 in some competitions; 90 is used uniformly and the simulator's
# rain/time-loss distribution absorbs the difference).
OVERS_PER_DAY = 90
LEGAL_BALLS_PER_DAY = OVERS_PER_DAY * 6
NEW_BALL_OVERS = 80


def scheduled_days_of(competition_id: str) -> int:
    competition = ALL_COMPETITION_BY_ID.get(competition_id)
    return competition.scheduled_days if competition else 0


def format_of(competition_id: str) -> str:
    competition = ALL_COMPETITION_BY_ID.get(competition_id)
    return competition.format if competition else "T20"


def overs_per_innings_of(competition_id: str) -> int:
    return FORMAT_OVERS[format_of(competition_id)]


def phase_for_over(match_format: str, over_index: int) -> str:
    """Innings phase label for a 0-based over index, per format.

    T20: powerplay 1-6, middle 7-15, death 16-20 (unchanged).
    ODI: powerplay 1-10, consolidation 11-25, middle 26-40,
    death 41-50. Era-dependent fielding restrictions within the ODI
    powerplay (pre-2005 no mandatory blocks, 2005-2011 batting/bowling
    powerplays, two new balls from 2011, 2015 restriction changes) are
    carried by ``rules_version_for`` rather than by relabelling phases,
    so phase stays a pure function of over and format.
    TEST: ball-age windows cycling every 80 overs (new ball available):
    overs 1-10 of each 80-over cycle are ``new_ball``, 11-40 ``middle``,
    41-80 ``old_ball``. Whether the bowling side actually took the new
    ball is not in Cricsheet; the window is the observable proxy.
    """

    if match_format == "TEST":
        cycle_over = over_index % NEW_BALL_OVERS
        if cycle_over < 10:
            return "new_ball"
        if cycle_over < 40:
            return "middle"
        return "old_ball"
    if match_format == "ODI":
        if over_index < 10:
            return "powerplay"
        if over_index < 25:
            return "consolidation"
        if over_index < 40:
            return "middle"
        return "death"
    if over_index < 6:
        return "powerplay"
    if over_index < 15:
        return "middle"
    return "death"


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
    competition = ALL_COMPETITION_BY_ID.get(competition_id)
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
    """Coarse rules era per competition.

    IPL distinguishes the Impact Player era. ODI/List A distinguishes
    the fielding-restriction / ball eras that change scoring incentives:
    pre-2005 (15-over restrictions, no powerplay blocks), 2005-2010
    (mandatory + batting/bowling powerplay blocks, one ball), 2011-2015
    (two new balls, batting/bowling powerplays), 2016+ (two new balls,
    no batting powerplay, relaxed death restrictions). Season start year
    is an approximation of the change dates; it is known pre-match, so
    it cannot leak.
    """

    if competition_id == "ipl":
        if season_start_year is not None and season_start_year >= 2023:
            return "ipl-impact-player-era"
        return "ipl-pre-impact-player-era"
    if format_of(competition_id) == "TEST":
        # Coarse multi-day eras: DRS was introduced in Tests in 2008 and
        # became near-universal in the 2010s; day/night pink-ball Tests
        # began in 2015 but are not identifiable per match in Cricsheet,
        # so they ride on the season feature, not a rules label.
        year = season_start_year or 9999
        if year < 2008:
            era = "pre-drs"
        elif year <= 2015:
            era = "drs-adoption"
        else:
            era = "drs-modern"
        return f"{competition_id}-{era}"
    if format_of(competition_id) == "ODI":
        year = season_start_year or 9999
        if year < 2005:
            era = "pre-powerplay-blocks"
        elif year <= 2010:
            era = "powerplay-blocks-one-ball"
        elif year <= 2015:
            era = "two-new-balls-powerplays"
        else:
            era = "two-new-balls-modern"
        return f"{competition_id}-{era}"
    return f"{competition_id}-standard"
