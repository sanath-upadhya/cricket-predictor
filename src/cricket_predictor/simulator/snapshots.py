"""Prior-match snapshot bundles for the simulator (Milestone 5).

Milestone 2 design: career, recent-form, matchup, venue and team features
are *prior-match only* snapshots, fixed for the duration of a match. The
simulator therefore does not recompute them ball by ball; it looks them up
from a :class:`SnapshotBundle` captured as of the match date, exactly as
``build_features`` computed them for that match's feature rows.

Bundles are produced by replaying the Milestone 2 ``_PriorState`` over
matches in date order (same-date matches share one snapshot, so a match
never sees itself or a same-day match). Only matches up to the 2025
validation season are ever applied here: the 2026 final-test season stays
sealed, matching Milestones 3 and 4.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import polars as pl

from cricket_predictor.features.build import (
    FEATURE_COLUMNS,
    _delivery_facts,
    _PriorState,
)

MAX_SEASON_START_YEAR = 2025

# Snapshot column groups, in FEATURE_COLUMNS order. Together with the
# match-state and current-match columns these partition FEATURE_COLUMNS;
# the partition is asserted in the tests.
BATTER_SNAPSHOT_COLUMNS: list[str] = [
    c
    for c in FEATURE_COLUMNS
    if c.startswith(
        (
            "batter_career_",
            "batter_days_since_",
            "batter_matches_prev_",
            "batter_form_",
            "exp_batter_",
        )
    )
]
BOWLER_SNAPSHOT_COLUMNS: list[str] = [
    c
    for c in FEATURE_COLUMNS
    if c.startswith(
        (
            "bowler_career_",
            "bowler_days_since_",
            "bowler_matches_prev_",
            "bowler_form_",
            "exp_bowler_",
        )
    )
]
MATCHUP_SNAPSHOT_COLUMNS: list[str] = [c for c in FEATURE_COLUMNS if c.startswith("matchup_")]
VENUE_TEAM_SNAPSHOT_COLUMNS: list[str] = [
    c
    for c in FEATURE_COLUMNS
    if c.startswith(("venue_prior_", "batting_team_prior_", "bowling_team_prior_"))
]
SNAPSHOT_COLUMNS: list[str] = [
    c
    for c in FEATURE_COLUMNS
    if c
    in set(
        BATTER_SNAPSHOT_COLUMNS
        + BOWLER_SNAPSHOT_COLUMNS
        + MATCHUP_SNAPSHOT_COLUMNS
        + VENUE_TEAM_SNAPSHOT_COLUMNS
    )
]


@dataclass
class SnapshotBundle:
    """Prior-match feature snapshots for one innings context.

    ``batter`` / ``bowler`` map player IDs to snapshot dicts (career + form
    columns), ``matchup`` maps (batter_id, bowler_id) pairs, and
    ``venue_team`` holds the venue + team-strength columns for the context.
    Values are floats, with ``None`` where Milestone 2 emits a null (for
    example form rates for a debutant with no prior balls).
    """

    batter: dict[str, dict[str, Any]] = field(default_factory=dict)
    bowler: dict[str, dict[str, Any]] = field(default_factory=dict)
    matchup: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)
    venue_team: dict[str, Any] = field(default_factory=dict)
    # Milestone 14: unknown-player prior snapshots (rem_* fallbacks),
    # static player attributes and venue physics for this context.
    # Empty on old bundles/fixtures: assembler falls back to format
    # priors and unknown categories.
    prior_batter: dict[str, Any] = field(default_factory=dict)
    prior_bowler: dict[str, Any] = field(default_factory=dict)
    player_attributes: dict[str, dict[str, Any]] = field(default_factory=dict)
    venue_physics: dict[str, Any] = field(default_factory=dict)


class PriorSnapshotProvider:
    """Snapshot lookup over a Milestone 2 ``_PriorState`` at a match date."""

    def __init__(self, prior: _PriorState, match_date: date) -> None:
        self._prior = prior
        self.match_date = match_date

    def bundle_for(
        self,
        batting_order: list[str] | tuple[str, ...],
        bowling_pool: list[str] | tuple[str, ...],
        venue_id: str | None,
        batting_team: str,
        bowling_team: str,
        competition_id: str = "ipl",
        batting_xi: list[str] | tuple[str, ...] | None = None,
        bowling_xi: list[str] | tuple[str, ...] | None = None,
    ) -> SnapshotBundle:
        """Capture snapshots for every batter/bowler/pair in a context.

        ``batting_xi``/``bowling_xi`` (Milestone 14 rem_*) widen the
        snapshot union beyond the simulation order/pool; matchup pairs
        stay order x pool.
        """
        from cricket_predictor.features.reference import (
            load_player_attributes,
            load_venue_physics,
            venue_physics_features,
        )

        prior = self._prior
        bundle = SnapshotBundle()
        for player_id in dict.fromkeys([*batting_order, *(batting_xi or ())]):
            snapshot = prior.batter_snapshot(player_id, self.match_date)
            bundle.batter[player_id] = {c: snapshot[c] for c in BATTER_SNAPSHOT_COLUMNS}
        for player_id in dict.fromkeys([*bowling_pool, *(bowling_xi or ())]):
            snapshot = prior.bowler_snapshot(player_id, self.match_date)
            bundle.bowler[player_id] = {c: snapshot[c] for c in BOWLER_SNAPSHOT_COLUMNS}
        prior_batter = prior.batter_snapshot("__prior__", self.match_date)
        prior_bowler = prior.bowler_snapshot("__prior__", self.match_date)
        bundle.prior_batter = {c: prior_batter[c] for c in BATTER_SNAPSHOT_COLUMNS}
        bundle.prior_bowler = {c: prior_bowler[c] for c in BOWLER_SNAPSHOT_COLUMNS}
        attributes = load_player_attributes()
        bundle.player_attributes = {
            player_id: attributes[player_id]
            for player_id in dict.fromkeys(
                [*batting_order, *bowling_pool, *(batting_xi or ()), *(bowling_xi or ())]
            )
            if player_id in attributes
        }
        bundle.venue_physics = venue_physics_features(venue_id, load_venue_physics())
        for batter_id in batting_order:
            for bowler_id in bowling_pool:
                snapshot = prior.matchup_snapshot(batter_id, bowler_id)
                bundle.matchup[(batter_id, bowler_id)] = {
                    c: snapshot[c] for c in MATCHUP_SNAPSHOT_COLUMNS
                }
        venue = prior.venue_snapshot(venue_id, competition_id)
        team = prior.team_snapshot(batting_team, bowling_team, competition_id)
        bundle.venue_team = {c: {**venue, **team}[c] for c in VENUE_TEAM_SNAPSHOT_COLUMNS}
        return bundle


def _eligible_matches(matches: pl.DataFrame) -> list[dict[str, Any]]:
    # Calendar-date cutoff: 2026 is the sealed final test across all
    # competitions, including seasons that straddle the new year.
    rows = (
        matches.filter(pl.col("match_date") < date(2026, 1, 1))
        .sort(["match_date", "match_id"])
        .to_dicts()
    )
    for row in rows:
        row.setdefault("competition_id", "ipl")
        if not row.get("competition_id"):
            row["competition_id"] = "ipl"
    return rows


class _DeliveriesByMatch:
    """Per-match delivery dicts sliced lazily from the columnar frame.

    Dict-ifying every pooled delivery at once would cost gigabytes; slicing
    one match at a time keeps snapshot building memory-flat.
    """

    def __init__(self, deliveries: pl.DataFrame) -> None:
        self._ordered = deliveries.sort(["match_id", "innings_index", "delivery_index_in_innings"])
        ids = self._ordered["match_id"].to_list()
        self._slices: dict[str, tuple[int, int]] = {}
        start = 0
        for i in range(1, len(ids) + 1):
            if i == len(ids) or ids[i] != ids[start]:
                self._slices[ids[start]] = (start, i)
                start = i

    def get(self, match_id: str, default=None):  # noqa: ANN001, ANN202
        bounds = self._slices.get(match_id)
        if bounds is None:
            return default if default is not None else []
        return self._ordered.slice(bounds[0], bounds[1] - bounds[0]).to_dicts()


class SnapshotBuilder:
    """Incremental prior-state replay over matches in date order.

    Iterate :meth:`date_batches`: for each date it yields the match rows
    and a provider over the prior state *before* that date; the date's
    matches are applied only after the caller resumes the generator, so
    same-date matches share one snapshot exactly as in ``build_features``.
    """

    def __init__(self, matches: pl.DataFrame, deliveries: pl.DataFrame) -> None:
        self._matches = _eligible_matches(matches)
        self._deliveries = _DeliveriesByMatch(deliveries)
        match_format = "T20"
        if "format" in matches.columns and matches.height:
            formats = set(matches["format"].unique().to_list())
            if len(formats) == 1:
                match_format = formats.pop()
        self._prior = _PriorState(match_format)

    def date_batches(
        self,
    ) -> Iterator[tuple[date, list[dict[str, Any]], PriorSnapshotProvider]]:
        index = 0
        rows = self._matches
        while index < len(rows):
            match_date = rows[index]["match_date"]
            batch = []
            while index < len(rows) and rows[index]["match_date"] == match_date:
                batch.append(rows[index])
                index += 1
            yield match_date, batch, PriorSnapshotProvider(self._prior, match_date)
            for match in batch:
                deliveries = self._deliveries.get(match["match_id"], [])
                facts = [_delivery_facts(delivery) for delivery in deliveries]
                self._prior.apply_match(match, deliveries, facts)


def snapshot_provider_as_of(
    matches: pl.DataFrame, deliveries: pl.DataFrame, as_of: date
) -> PriorSnapshotProvider:
    """Provider over matches played strictly before ``as_of``.

    Matches on ``as_of`` itself are excluded, matching the Milestone 2
    same-date snapshot rule. Seasons after 2025 are never applied.
    """
    builder = SnapshotBuilder(matches, deliveries)
    provider = PriorSnapshotProvider(builder._prior, as_of)
    for match_date, _batch, date_provider in builder.date_batches():
        if match_date >= as_of:
            break
        provider = PriorSnapshotProvider(builder._prior, as_of)
        _ = date_provider
    return provider
