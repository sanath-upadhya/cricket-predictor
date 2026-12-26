"""Milestone 6 tracking enrichment: Ari Adaikalam / Cricinfo tendencies.

Source: "The Ultimate Ball-by-Ball Cricket Dataset" (Ari Adaikalam,
Kaggle), ``cricinfo_tracking.csv`` — Cricinfo-derived ball line/length,
shot played/control, wagon wheel and delivery timestamps, joined on
``match_id + innings + delivery_number``. The file was obtained through
Kaggle's public dataset download endpoint (no credentials). Licensing
is unresolved for public/commercial use (PLAN.md Section 13): tracking
data and row-level derivatives are never committed and features stay
behind a flag that is off by default. The owner has decided the app is
personal-use only and non-commercial (possibly shared privately), so
enabling tracking in that private deployment is acceptable if the gate
passes; public redistribution of the data remains out.

Permitted feature uses only (current-ball line/length/shot would leak
the outcome):

- Prior-match-only tendency snapshots, shrunk toward prior-date global
  shares: bowler line/length distribution and induced shot control;
  batter shot-family distribution, shot control and wagon in-ring rate.
  Matches on the same date share one snapshot, exactly as Milestone 2
  career/form features.
- Previous-delivery descriptive indicators within the innings (the
  previous ball's line/length/control are known before this ball).

Coverage reality (audited in the Milestone 6 report): shot/wagon fields
cover ~99%/85% of IPL deliveries across all seasons, but line/length
and timestamps are essentially absent before 2014 / 2020 respectively
and ~99.5%+ after. Tendency features therefore carry exposure counts
so the model can discount thin histories, and unseen/thin players get
the prior-date global shares.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import polars as pl

TRACKING_REQUIRED_COLUMNS: tuple[str, ...] = (
    "match_id",
    "innings",
    "delivery_number",
    "ball_line",
    "ball_length",
    "shot_played",
    "shot_control",
    "wagon_x",
    "wagon_in_ring",
    "wagon_y",
    "shot_direction",
    "ball_timestamp",
)

LINE_CATEGORIES: tuple[str, ...] = (
    "wide outside offstump",
    "outside offstump",
    "on the stumps",
    "down leg",
    "wide down leg",
)
LENGTH_CATEGORIES: tuple[str, ...] = (
    "full toss",
    "yorker",
    "full",
    "good length",
    "short of a good length",
    "short",
)

# Shot families: a coarse, predeclared grouping of Cricinfo shot labels.
SHOT_FAMILIES: dict[str, tuple[str, ...]] = {
    "drive": (
        "on drive",
        "cover drive",
        "off side drive on front foot",
        "off side drive on back foot",
        "on side drive on front foot",
        "on side drive on back foot",
        "straight drive",
        "square drive",
    ),
    "flick_glance": ("flick", "leg glance", "paddle away"),
    "pull_hook": (
        "pull",
        "pull hook on back foot",
        "pull hook on front foot",
        "hook",
        "reverse pull",
    ),
    "cut": (
        "cut shot",
        "cut shot on back foot",
        "cut shot on front foot",
        "late cut",
        "dab",
        "steered",
    ),
    "sweep": ("sweep shot", "sweep", "reverse sweep", "slog sweep", "paddle sweep"),
    "slog_ramp": ("slog shot", "ramp", "upper cut", "reverse scoop"),
    "defence_leave": (
        "defended",
        "forward defence",
        "back defence",
        "left alone",
        "no shot",
        "padded away",
        "push",
    ),
}
_SHOT_TO_FAMILY = {shot: family for family, shots in SHOT_FAMILIES.items() for shot in shots}

# Shrinkage strength (pseudo-balls at the prior-date global shares).
TENDENCY_PRIOR_BALLS = 50.0


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


BOWLER_TENDENCY_COLUMNS: tuple[str, ...] = (
    ("trk_bowler_tracked_balls",)
    + tuple(f"trk_bowler_line_{_slug(c)}" for c in LINE_CATEGORIES)
    + tuple(f"trk_bowler_length_{_slug(c)}" for c in LENGTH_CATEGORIES)
    + ("trk_bowler_induced_not_in_control", "trk_bowler_wagon_in_ring")
)
BATTER_TENDENCY_COLUMNS: tuple[str, ...] = (
    ("trk_batter_tracked_balls",)
    + tuple(f"trk_batter_shot_{family}" for family in SHOT_FAMILIES)
    + ("trk_batter_in_control", "trk_batter_wagon_in_ring")
)
PREV_DELIVERY_COLUMNS: tuple[str, ...] = (
    ("trk_prev_available",)
    + tuple(f"trk_prev_line_{_slug(c)}" for c in LINE_CATEGORIES)
    + tuple(f"trk_prev_length_{_slug(c)}" for c in LENGTH_CATEGORIES)
    + ("trk_prev_not_in_control", "trk_prev_wagon_in_ring")
)
TRACKING_FEATURE_COLUMNS: tuple[str, ...] = (
    BOWLER_TENDENCY_COLUMNS + BATTER_TENDENCY_COLUMNS + PREV_DELIVERY_COLUMNS
)


def load_tracking(path: str | Path, match_ids: list[str] | None = None) -> pl.DataFrame:
    """Load ``cricinfo_tracking.csv`` (optionally restricted to matches)."""
    lazy = pl.scan_csv(path, schema_overrides={"match_id": pl.String})
    missing = set(TRACKING_REQUIRED_COLUMNS) - set(lazy.collect_schema().names())
    if missing:
        raise ValueError(f"Tracking file missing required columns: {sorted(missing)}")
    if match_ids is not None:
        lazy = lazy.filter(pl.col("match_id").is_in(match_ids))
    return lazy.collect()


def audit_tracking(features: pl.DataFrame, tracking: pl.DataFrame) -> dict:
    """IPL coverage/join audit against canonical delivery feature rows.

    ``features`` must already be restricted to seasons up to 2025 (the
    sealed 2026 season is never audited into training decisions).
    """
    joined = features.join(
        tracking,
        left_on=["match_id", "innings_index", "delivery_index_in_innings"],
        right_on=["match_id", "innings", "delivery_number"],
        how="left",
        suffix="_tracking",
    )
    fields = (
        "ball_line",
        "ball_length",
        "shot_played",
        "shot_control",
        "wagon_x",
        "wagon_in_ring",
        "shot_direction",
        "ball_timestamp",
    )
    by_season = (
        joined.group_by("season_start_year")
        .agg(
            [pl.len().alias("deliveries")]
            + [pl.col(field).is_not_null().mean().alias(field) for field in fields]
        )
        .sort("season_start_year")
    )
    tracking_match_ids = set(tracking["match_id"].unique().to_list())
    feature_match_ids = set(features["match_id"].unique().to_list())
    return {
        "deliveries": features.height,
        "matches": len(feature_match_ids),
        "tracking_rows_for_matches": tracking.height,
        "matches_with_tracking_rows": len(feature_match_ids & tracking_match_ids),
        "matches_without_tracking_rows": sorted(feature_match_ids - tracking_match_ids),
        "join_rate": (
            joined.filter(pl.col("shot_played").is_not_null()).height / features.height
            if features.height
            else float("nan")
        ),
        "field_coverage": {field: float(joined[field].is_not_null().mean()) for field in fields},
        "by_season": by_season.to_dicts(),
        "line_values": tracking["ball_line"].value_counts().to_dicts(),
        "length_values": tracking["ball_length"].value_counts().to_dicts(),
    }


def _shrunk_shares(
    counts: Counter, categories: tuple[str, ...], global_counts: Counter
) -> list[float]:
    total_global = sum(global_counts.get(c, 0) for c in categories)
    if total_global > 0:
        prior = [global_counts.get(c, 0) / total_global for c in categories]
    else:
        prior = [1.0 / len(categories)] * len(categories)
    exposure = sum(counts.get(c, 0) for c in categories)
    return [
        (counts.get(c, 0) + TENDENCY_PRIOR_BALLS * prior[i]) / (exposure + TENDENCY_PRIOR_BALLS)
        for i, c in enumerate(categories)
    ]


def _shrunk_rate(successes: int, trials: int, global_successes: int, global_trials: int) -> float:
    prior = global_successes / global_trials if global_trials else 0.5
    return (successes + TENDENCY_PRIOR_BALLS * prior) / (trials + TENDENCY_PRIOR_BALLS)


def build_tracking_features(features: pl.DataFrame, tracking: pl.DataFrame) -> pl.DataFrame:
    """Attach prior-match tendency + previous-delivery tracking features.

    ``features`` rows keep their order. Tendencies snapshot by match
    date (same-date matches share a snapshot and never see each other);
    a match's own tracking rows update tendencies only for later dates.
    Previous-delivery indicators come from the immediately preceding
    delivery of the same innings.
    """
    joined = features.join(
        tracking.select(
            [
                "match_id",
                "innings",
                "delivery_number",
                "ball_line",
                "ball_length",
                "shot_played",
                "shot_control",
                "wagon_in_ring",
            ]
        ),
        left_on=["match_id", "innings_index", "delivery_index_in_innings"],
        right_on=["match_id", "innings", "delivery_number"],
        how="left",
    )
    # Previous-delivery descriptive values within each innings. The join
    # preserves features row order; sort a copy for shifting, then map
    # back by position.
    order = np.lexsort(
        (
            joined["delivery_index_in_innings"].to_numpy(),
            joined["innings_index"].to_numpy(),
            joined["match_id"].cast(pl.Categorical).to_physical().to_numpy(),
        )
    )
    sorted_frame = joined[order]
    prev = sorted_frame.select(
        ["match_id", "innings_index", "ball_line", "ball_length", "shot_control", "wagon_in_ring"]
    ).with_columns(
        pl.col("ball_line").shift(1).alias("prev_line"),
        pl.col("ball_length").shift(1).alias("prev_length"),
        pl.col("shot_control").shift(1).alias("prev_control"),
        pl.col("wagon_in_ring").shift(1).alias("prev_in_ring"),
        (
            (pl.col("match_id") == pl.col("match_id").shift(1))
            & (pl.col("innings_index") == pl.col("innings_index").shift(1))
        ).alias("prev_same_innings"),
    )
    inverse = np.empty(len(order), dtype=np.int64)
    inverse[order] = np.arange(len(order))
    prev = prev[inverse]
    same_innings = prev["prev_same_innings"].fill_null(False).to_numpy()
    prev_line = prev["prev_line"].to_list()
    prev_length = prev["prev_length"].to_list()
    prev_control = prev["prev_control"].to_list()
    prev_in_ring = prev["prev_in_ring"].to_list()

    # Tendency state, updated date by date after snapshotting that date.
    bowler_line: dict[str, Counter] = defaultdict(Counter)
    bowler_length: dict[str, Counter] = defaultdict(Counter)
    bowler_control: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    bowler_ring: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    batter_shot: dict[str, Counter] = defaultdict(Counter)
    batter_control: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    batter_ring: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    global_line: Counter = Counter()
    global_length: Counter = Counter()
    global_shot: Counter = Counter()
    global_control = [0, 0]  # not-in-control successes, trials
    global_ring = [0, 0]

    match_dates = joined["match_date"].to_list()
    strikers = joined["striker_id"].to_list()
    bowlers = joined["bowler_id"].to_list()
    lines = joined["ball_line"].to_list()
    lengths = joined["ball_length"].to_list()
    shots = joined["shot_played"].to_list()
    controls = joined["shot_control"].to_list()
    rings = joined["wagon_in_ring"].to_list()

    out: dict[str, np.ndarray] = {
        column: np.zeros(joined.height, dtype=np.float64) for column in TRACKING_FEATURE_COLUMNS
    }
    # Cache per-player tendency vectors within a date snapshot.
    bowler_cache: dict[str, list[float]] = {}
    batter_cache: dict[str, list[float]] = {}

    def bowler_vector(bowler: str) -> list[float]:
        if bowler not in bowler_cache:
            line_counts = bowler_line.get(bowler, Counter())
            length_counts = bowler_length.get(bowler, Counter())
            exposure = sum(length_counts.values())
            control = bowler_control.get(bowler, [0, 0])
            ring = bowler_ring.get(bowler, [0, 0])
            bowler_cache[bowler] = (
                [float(np.log1p(exposure))]
                + _shrunk_shares(line_counts, LINE_CATEGORIES, global_line)
                + _shrunk_shares(length_counts, LENGTH_CATEGORIES, global_length)
                + [
                    _shrunk_rate(control[0], control[1], global_control[0], global_control[1]),
                    _shrunk_rate(ring[0], ring[1], global_ring[0], global_ring[1]),
                ]
            )
        return bowler_cache[bowler]

    def batter_vector(batter: str) -> list[float]:
        if batter not in batter_cache:
            shot_counts = batter_shot.get(batter, Counter())
            exposure = sum(shot_counts.values())
            control = batter_control.get(batter, [0, 0])
            ring = batter_ring.get(batter, [0, 0])
            # Batter control prior is the complement of the global
            # not-in-control rate.
            batter_cache[batter] = (
                [float(np.log1p(exposure))]
                + _shrunk_shares(shot_counts, tuple(SHOT_FAMILIES), global_shot)
                + [
                    _shrunk_rate(
                        control[0],
                        control[1],
                        global_control[1] - global_control[0],
                        global_control[1],
                    ),
                    _shrunk_rate(ring[0], ring[1], global_ring[0], global_ring[1]),
                ]
            )
        return batter_cache[batter]

    indices_by_date: dict[object, list[int]] = defaultdict(list)
    for i, match_date in enumerate(match_dates):
        indices_by_date[match_date].append(i)

    for match_date in sorted(indices_by_date):
        indices = indices_by_date[match_date]
        bowler_cache.clear()
        batter_cache.clear()
        for i in indices:
            for column, value in zip(
                BOWLER_TENDENCY_COLUMNS, bowler_vector(bowlers[i]), strict=True
            ):
                out[column][i] = value
            for column, value in zip(
                BATTER_TENDENCY_COLUMNS, batter_vector(strikers[i]), strict=True
            ):
                out[column][i] = value
            if same_innings[i] and (prev_line[i] is not None or prev_length[i] is not None):
                out["trk_prev_available"][i] = 1.0
                if prev_line[i] in LINE_CATEGORIES:
                    out[f"trk_prev_line_{_slug(prev_line[i])}"][i] = 1.0
                if prev_length[i] in LENGTH_CATEGORIES:
                    out[f"trk_prev_length_{_slug(prev_length[i])}"][i] = 1.0
                out["trk_prev_not_in_control"][i] = (
                    1.0 if prev_control[i] == "not in control" else 0.0
                )
                out["trk_prev_wagon_in_ring"][i] = 1.0 if prev_in_ring[i] else 0.0
        # Only now does this date's tracking enter tendency state.
        for i in indices:
            if lines[i] in LINE_CATEGORIES:
                bowler_line[bowlers[i]][lines[i]] += 1
                global_line[lines[i]] += 1
            if lengths[i] in LENGTH_CATEGORIES:
                bowler_length[bowlers[i]][lengths[i]] += 1
                global_length[lengths[i]] += 1
            family = _SHOT_TO_FAMILY.get(shots[i])
            if family is not None:
                batter_shot[strikers[i]][family] += 1
                global_shot[family] += 1
            if controls[i] in ("in control", "not in control"):
                not_in_control = controls[i] == "not in control"
                bowler_control[bowlers[i]][0] += int(not_in_control)
                bowler_control[bowlers[i]][1] += 1
                batter_control[strikers[i]][0] += int(not not_in_control)
                batter_control[strikers[i]][1] += 1
                global_control[0] += int(not_in_control)
                global_control[1] += 1
            if rings[i] is not None:
                in_ring = bool(rings[i])
                bowler_ring[bowlers[i]][0] += int(in_ring)
                bowler_ring[bowlers[i]][1] += 1
                batter_ring[strikers[i]][0] += int(in_ring)
                batter_ring[strikers[i]][1] += 1
                global_ring[0] += int(in_ring)
                global_ring[1] += 1

    return features.with_columns(
        [pl.Series(column, out[column]) for column in TRACKING_FEATURE_COLUMNS]
    )
