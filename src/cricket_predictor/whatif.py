"""What-if counterfactual simulator (Milestone 11).

Pick a historical men's T20 or ODI/List A match, branch at a delivery, apply a
structured edit (dismiss a batter, flip an outcome, change the target,
swap batting-order positions, change a bowler's over) and simulate the
rest of the match against the unedited branch. The two branches share
common random numbers — the same uniform streams per simulation index
and step — so the paired delta is far less noisy than two independent
runs. Results are distributions, never a single "the result would have
been X": this is a model counterfactual under stated captaincy
assumptions, not causal proof.

Historical data ships in bundle format v4/v5 as compact encoded history
(``data/history.npz`` for T20, ``data/history_odi.npz`` for ODI/List A,
each with its index JSON): every pre-2026 delivery of the pooled
competitions in typed arrays, plus per-match
prior-context aggregates captured during encoding. Prior-match feature
snapshots for a historical match are reconstructed exactly as of its
date (same-date matches excluded, Milestone 2 rule) by scanning the
encoded prefix and populating a ``_PriorState`` with the needed
aggregates, so the feature assembler sees point-in-time inputs — never
end-2025 form leaking into a 2015 match. The 2026 sealed season is
excluded from the history by construction.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from cricket_predictor.competitions import FORMAT_MAX_BOWLER_OVERS, FORMAT_OVERS, format_of
from cricket_predictor.evaluation.metrics import OUTCOME_CLASSES, encode_outcomes
from cricket_predictor.features.build import _PriorState, _RecentWindow
from cricket_predictor.simulator.engine import (
    EventTable,
    InitialState,
    InningsContext,
    SimulationState,
    bowling_schedule,
    phase_for_over,
    summarise_distribution,
)
from cricket_predictor.simulator.particle_filter import (
    FactorPredictor,
    ParticleFilter,
    format_constants,
    particle_count,
    particle_filter_enabled,
)
from cricket_predictor.simulator.snapshots import PriorSnapshotProvider, SnapshotBundle

HISTORY_FORMAT = 1
_BOWLER_WICKET_KINDS = {"bowled", "caught", "caught and bowled", "lbw", "stumped", "hit wicket"}
_FLAG_WIDE, _FLAG_NO_BALL, _FLAG_LEGAL, _FLAG_SUPER = 1, 2, 4, 8

# Per-match prior-context aggregates captured at encode time (raw sums,
# before shrinkage): global priors, venue scoring/par, and team
# batting/bowling for team_1 and team_2. Column order is stored in the
# index so the layout can evolve.
CONTEXT_AGG_COLUMNS: tuple[str, ...] = (
    "global_batter_balls", "global_batter_runs", "global_batter_dismissals",
    "global_batter_dots", "global_batter_fours", "global_batter_sixes",
    "global_bowler_attempts", "global_bowler_legal", "global_bowler_conceded",
    "global_bowler_wickets", "global_bowler_dots", "global_bowler_fours",
    "global_bowler_sixes", "global_bowler_wides", "global_bowler_no_balls",
    "global_scoring_legal", "global_scoring_runs", "global_scoring_wickets",
    "global_par_matches", "global_par_runs",
    "venue_matches", "venue_legal", "venue_runs", "venue_wickets",
    "venue_par_matches", "venue_par_runs",
    "team1_matches", "team1_batting_legal", "team1_batting_runs",
    "team1_batting_wickets", "team1_bowling_legal", "team1_bowling_runs",
    "team1_bowling_wickets",
    "team2_matches", "team2_batting_legal", "team2_batting_runs",
    "team2_batting_wickets", "team2_bowling_legal", "team2_bowling_runs",
    "team2_bowling_wickets",
)  # fmt: skip


# ---------------------------------------------------------------------------
# Encoding (bundle build time)
# ---------------------------------------------------------------------------


def _context_agg_row(prior: _PriorState, match: dict[str, Any]) -> list[float]:
    competition_id = match.get("competition_id") or "ipl"
    venue_key = (competition_id, match["venue_id"])
    venue = prior.venue_scoring.get(venue_key) or {"legal": 0, "runs": 0, "wickets": 0}
    par = prior.venue_par.get(venue_key) or {"matches": 0, "runs": 0}
    gb, gw, gs = prior.global_batter, prior.global_bowler, prior.global_scoring
    row = [
        gb["balls"], gb["runs"], gb["dismissals"], gb["dots"], gb["fours"], gb["sixes"],
        gw["attempts"], gw["legal"], gw["conceded"], gw["wickets"], gw["dots"],
        gw["fours"], gw["sixes"], gw["wides"], gw["no_balls"],
        gs["legal"], gs["runs"], gs["wickets"],
        prior.global_par["matches"], prior.global_par["runs"],
        prior.venue_matches.get(venue_key, 0), venue["legal"], venue["runs"],
        venue["wickets"], par["matches"], par["runs"],
    ]  # fmt: skip
    for team in (match["team_1"], match["team_2"]):
        key = (competition_id, team)
        batting = prior.team_batting.get(key) or {"legal": 0, "runs": 0, "wickets": 0}
        bowling = prior.team_bowling.get(key) or {"legal": 0, "runs": 0, "wickets": 0}
        row += [
            prior.team_matches.get(key, 0),
            batting["legal"],
            batting["runs"],
            batting["wickets"],
            bowling["legal"],
            bowling["runs"],
            bowling["wickets"],
        ]
    return [float(v) for v in row]


def encode_history(
    matches: pl.DataFrame,
    deliveries: pl.DataFrame,
    players: pl.DataFrame,
    venues: pl.DataFrame,
    match_weather: pl.DataFrame | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Encode pre-2026 history (one format) into index + typed arrays.

    Matches are ordered by (date, match_id) — the Milestone 2 snapshot
    order — and deliveries follow match order, so the prior history for
    a match is a prefix slice ending at the first same-date match.
    Columnar throughout: dict-ifying 2.18M deliveries would OOM the
    bundle build.
    """
    from cricket_predictor.simulator.snapshots import SnapshotBuilder

    match_columns = [
        "match_id",
        "competition_id",
        "season",
        "match_date",
        "event_name",
        "venue_id",
        "team_1",
        "team_2",
        "team_1_player_ids",
        "team_2_player_ids",
        "toss_winner",
        "toss_decision",
        "winner",
        "outcome_result",
        "outcome_by_runs",
        "outcome_by_wickets",
        "rules_version",
    ]
    matches = (
        matches.select([c for c in match_columns if c in matches.columns])
        .filter(pl.col("match_date") < date(2026, 1, 1))
        .sort(["match_date", "match_id"])
    )
    match_rows = matches.to_dicts()
    for row in match_rows:
        row["competition_id"] = row.get("competition_id") or "ipl"
    match_format = format_of(match_rows[0]["competition_id"]) if match_rows else "T20"
    scheduled_overs = FORMAT_OVERS[match_format]
    match_order = {row["match_id"]: i for i, row in enumerate(match_rows)}
    player_ids = players["player_id"].to_list()
    player_index = {pid: i for i, pid in enumerate(player_ids)}
    player_names = players["display_name"].to_list()
    teams = sorted({row["team_1"] for row in match_rows} | {row["team_2"] for row in match_rows})
    team_index = {team: i for i, team in enumerate(teams)}
    venue_rows = venues.to_dicts()
    venue_index = {row["venue_id"]: i for i, row in enumerate(venue_rows)}

    delivery_columns = [
        "match_id",
        "match_date",
        "innings_index",
        "innings_team",
        "bowling_team",
        "is_super_over",
        "target_runs",
        "target_overs",
        "over_index",
        "delivery_index_in_innings",
        "striker_id",
        "non_striker_id",
        "bowler_id",
        "runs_batter",
        "runs_extras",
        "runs_total",
        "extras_byes",
        "extras_leg_byes",
        "extras_penalty",
        "is_wide",
        "is_no_ball",
        "is_legal_delivery",
        "wicket_count",
        "dismissal_kinds",
        "players_out_ids",
    ]
    deliveries = (
        deliveries.select(delivery_columns)
        .filter(pl.col("match_date") < date(2026, 1, 1))
        .with_columns(
            pl.col("match_id").replace_strict(match_order, return_dtype=pl.Int64).alias("_ord")
        )
        .sort(["_ord", "innings_index", "delivery_index_in_innings"])
    )
    kinds = sorted(
        deliveries.select(pl.col("dismissal_kinds").explode().drop_nulls().unique())[
            "dismissal_kinds"
        ].to_list()
    )
    kind_index = {kind: i for i, kind in enumerate(kinds)}

    def player_column(name: str) -> np.ndarray:
        return (
            deliveries.select(
                pl.col(name)
                .replace_strict(player_index, default=-1, return_dtype=pl.Int64)
                .alias(name)
            )[name]
            .to_numpy()
            .astype(np.int32)
        )

    n = deliveries.height
    order_arr = deliveries["_ord"].to_numpy().astype(np.int64)
    innings_arr = deliveries["innings_index"].to_numpy().astype(np.int8)
    flags = (
        deliveries["is_wide"].to_numpy().astype(np.uint8) * _FLAG_WIDE
        + deliveries["is_no_ball"].to_numpy().astype(np.uint8) * _FLAG_NO_BALL
        + deliveries["is_legal_delivery"].to_numpy().astype(np.uint8) * _FLAG_LEGAL
        + deliveries["is_super_over"].to_numpy().astype(np.uint8) * _FLAG_SUPER
    )
    arrays: dict[str, np.ndarray] = {
        "innings": innings_arr,
        "striker": player_column("striker_id"),
        "non_striker": player_column("non_striker_id"),
        "bowler": player_column("bowler_id"),
        "player_out_1": np.full(n, -1, dtype=np.int32),
        "player_out_2": np.full(n, -1, dtype=np.int32),
        "kind_1": np.full(n, -1, dtype=np.int8),
        "kind_2": np.full(n, -1, dtype=np.int8),
        "runs_batter": deliveries["runs_batter"].to_numpy().astype(np.int8),
        "runs_extras": deliveries["runs_extras"].to_numpy().astype(np.int8),
        "runs_total": deliveries["runs_total"].to_numpy().astype(np.int8),
        "extras_byes": deliveries["extras_byes"].fill_null(0).to_numpy().astype(np.int8),
        "extras_leg_byes": deliveries["extras_leg_byes"].fill_null(0).to_numpy().astype(np.int8),
        "extras_penalty": deliveries["extras_penalty"].fill_null(0).to_numpy().astype(np.int8),
        "flags": flags,
        "over": deliveries["over_index"].to_numpy().astype(np.int8),
    }
    outs_list = deliveries["players_out_ids"].to_list()
    kinds_list = deliveries["dismissal_kinds"].to_list()
    retired_matches: set[int] = set()
    for pos in range(n):
        outs = outs_list[pos] or []
        if outs:
            arrays["player_out_1"][pos] = player_index.get(outs[0], -1)
            if len(outs) > 1:
                arrays["player_out_2"][pos] = player_index.get(outs[1], -1)
        row_kinds = kinds_list[pos] or []
        if row_kinds:
            arrays["kind_1"][pos] = kind_index[row_kinds[0]]
            if len(row_kinds) > 1:
                arrays["kind_2"][pos] = kind_index[row_kinds[1]]
            if any(k in ("retired hurt", "retired not out") for k in row_kinds):
                retired_matches.add(int(order_arr[pos]))
    del outs_list, kinds_list

    # Player appearances (striker/non-striker/bowler/out), for exact
    # player_matches / days-since / recent-match snapshots.
    player_matches: dict[int, set[int]] = {}
    for column in ("striker", "non_striker", "bowler", "player_out_1", "player_out_2"):
        values = arrays[column]
        valid = values >= 0
        for player_idx, match_idx in zip(
            values[valid].tolist(), order_arr[valid].tolist(), strict=True
        ):
            player_matches.setdefault(player_idx, set()).add(match_idx)

    # Per-match prior-context aggregates via one prior-state pass.
    context_agg = np.zeros((len(match_rows), len(CONTEXT_AGG_COLUMNS)), dtype=np.float64)
    builder = SnapshotBuilder(matches, deliveries.drop("_ord"))
    for _match_date, batch, provider in builder.date_batches():
        for match in batch:
            context_agg[match_order[match["match_id"]]] = _context_agg_row(
                provider._prior,
                match,  # noqa: SLF001 - exact prior state
            )
    arrays["context_agg"] = context_agg
    del builder

    offsets = np.zeros(len(player_ids) + 1, dtype=np.int64)
    flat: list[int] = []
    for i in range(len(player_ids)):
        played = sorted(player_matches.get(i, set()))
        flat.extend(played)
        offsets[i + 1] = offsets[i] + len(played)
    arrays["player_match_offsets"] = offsets
    arrays["player_match_flat"] = np.array(flat, dtype=np.int32)

    # Innings bounds + aggregates from the sorted arrays.
    innings_team = deliveries["innings_team"].to_list()
    bowling_team = deliveries["bowling_team"].to_list()
    target_runs = deliveries["target_runs"].to_list()
    target_overs = deliveries["target_overs"].to_list()
    wicket_count = deliveries["wicket_count"].to_numpy()
    bounds: dict[tuple[int, int], tuple[int, int]] = {}
    if n:
        change = np.flatnonzero(
            (order_arr[1:] != order_arr[:-1]) | (innings_arr[1:] != innings_arr[:-1])
        )
        starts = np.concatenate([[0], change + 1])
        ends = np.concatenate([change + 1, [n]])
        for start, end in zip(starts.tolist(), ends.tolist(), strict=True):
            bounds[(int(order_arr[start]), int(innings_arr[start]))] = (start, end)

    def pidx(player_id: str | None) -> int:
        return player_index.get(player_id, -1) if player_id else -1

    index_matches: list[dict[str, Any]] = []
    for order, row in enumerate(match_rows):
        innings_entries = []
        for innings in (1, 2):
            entry_bounds = bounds.get((order, innings))
            if entry_bounds is None:
                continue
            start, end = entry_bounds
            innings_entries.append(
                {
                    "number": innings,
                    "start": start,
                    "end": end,
                    "batting_team": team_index[innings_team[start]],
                    "bowling_team": team_index[bowling_team[start]],
                    "target": target_runs[start] if innings == 2 else None,
                    "target_overs": target_overs[start] if innings == 2 else None,
                    "total": int(arrays["runs_total"][start:end].astype(np.int64).sum()),
                    "wickets": int(wicket_count[start:end].sum()),
                    "legal_balls": int(((flags[start:end] & _FLAG_LEGAL) != 0).sum()),
                }
            )
        # Eligible: two full-length innings with an unrevised target.
        # Rain-shortened and DLS-revised matches (target != total + 1 or
        # target overs < scheduled) are excluded: branching them would
        # need a DLS model this simulator deliberately does not have.
        eligible = (
            len(innings_entries) == 2
            and innings_entries[1]["target_overs"] in (scheduled_overs, float(scheduled_overs))
            and innings_entries[1]["target"] == innings_entries[0]["total"] + 1
            and (row["winner"] is not None or row["outcome_result"] == "tie")
            and order not in retired_matches
        )
        index_matches.append(
            {
                "id": row["match_id"],
                "competition": row["competition_id"],
                "format": match_format,
                "date": str(row["match_date"]),
                "season": row["season"],
                "event": row.get("event_name"),
                "venue": venue_index.get(row["venue_id"], -1),
                "team1": team_index[row["team_1"]],
                "team2": team_index[row["team_2"]],
                "team1_players": [pidx(p) for p in (row["team_1_player_ids"] or [])],
                "team2_players": [pidx(p) for p in (row["team_2_player_ids"] or [])],
                "toss_winner": team_index.get(row["toss_winner"], -1),
                "toss_decision": row["toss_decision"],
                "winner": team_index.get(row["winner"], -1),
                "outcome_result": row["outcome_result"],
                "outcome_by_runs": row["outcome_by_runs"],
                "outcome_by_wickets": row["outcome_by_wickets"],
                "rules_version": row["rules_version"],
                "eligible": bool(eligible),
                "innings": innings_entries,
            }
        )
    # Milestone 14: actual per-match ODI morning weather, held fixed in
    # the counterfactual. Absent (old bundles / T20) -> median path.
    weather_columns: list[str] = []
    if match_weather is not None and match_weather.height:
        from cricket_predictor.enrichment.weather import ODI_MATCH_WEATHER_COLUMNS

        weather_columns = [c for c in ODI_MATCH_WEATHER_COLUMNS if c in match_weather.columns]
        by_match = {row["match_id"]: row for row in match_weather.iter_rows(named=True)}
        weather_matrix = np.full((len(match_rows), len(weather_columns)), np.nan, dtype=np.float32)
        for order, row in enumerate(match_rows):
            entry = by_match.get(row["match_id"])
            if entry is None:
                continue
            for j, column in enumerate(weather_columns):
                if entry[column] is not None:
                    weather_matrix[order, j] = float(entry[column])
        arrays["match_weather"] = weather_matrix
    index = {
        "format": HISTORY_FORMAT,
        "match_weather_columns": weather_columns,
        "match_format": match_format,
        "players": player_ids,
        "player_names": player_names,
        "teams": teams,
        "venues": [[row["venue_id"], row["venue_name"], row.get("city")] for row in venue_rows],
        "dismissal_kinds": kinds,
        "context_agg_columns": list(CONTEXT_AGG_COLUMNS),
        "matches": index_matches,
    }
    return index, arrays


def write_history(
    output_dir: Path,
    matches: pl.DataFrame,
    deliveries: pl.DataFrame,
    players: pl.DataFrame,
    venues: pl.DataFrame,
    prefix: str = "history",
    match_weather: pl.DataFrame | None = None,
) -> dict[str, Any]:
    """Write history files into a bundle ``data/`` directory."""
    index, arrays = encode_history(
        matches, deliveries, players, venues, match_weather=match_weather
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / f"{prefix}.npz", **arrays)
    (output_dir / f"{prefix}_index.json").write_text(json.dumps(index, sort_keys=True))
    return {
        "history_matches": len(index["matches"]),
        "history_deliveries": int(len(arrays["innings"])),
        "history_eligible": sum(1 for m in index["matches"] if m["eligible"]),
        "history_weather_matches": int(
            np.nansum(arrays["match_weather"][:, 0] > 0)
            if "match_weather" in arrays and arrays["match_weather"].shape[1]
            else 0
        ),
    }


# ---------------------------------------------------------------------------
# History store (serving)
# ---------------------------------------------------------------------------


class HistoryStore:
    """Encoded historical matches + exact as-of snapshot reconstruction."""

    def __init__(self, index: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
        self.index = index
        self.arrays = arrays
        self.match_format: str = index.get("match_format", "T20")
        self.matches: list[dict[str, Any]] = index["matches"]
        self.by_id = {m["id"]: i for i, m in enumerate(self.matches)}
        self.players: list[str] = index["players"]
        self.player_names: list[str] = index["player_names"]
        self.player_index = {pid: i for i, pid in enumerate(self.players)}
        self.teams: list[str] = index["teams"]
        self.venues: list[list[Any]] = index["venues"]
        self.kinds: list[str] = index["dismissal_kinds"]
        self._dates = [date.fromisoformat(m["date"]) for m in self.matches]
        self._snapshot_cache: dict[tuple[Any, ...], SnapshotBundle] = {}
        # First delivery offset of each match (any innings, incl. super).
        self._match_start = np.zeros(len(self.matches) + 1, dtype=np.int64)
        starts = []
        for match in self.matches:
            starts.append(min((inn["start"] for inn in match["innings"]), default=None))
        # Matches are date-ordered and deliveries follow match order, so
        # innings starts are non-decreasing; fill gaps (no innings 1/2).
        last = 0
        for i, start in enumerate(starts):
            if start is None:
                start = last
            self._match_start[i] = start
            last = start
        self._match_start[len(self.matches)] = len(arrays["innings"])

    @classmethod
    def load(cls, bundle_dir: Path, prefix: str = "history") -> HistoryStore | None:
        index_path = bundle_dir / "data" / f"{prefix}_index.json"
        arrays_path = bundle_dir / "data" / f"{prefix}.npz"
        if not index_path.is_file() or not arrays_path.is_file():
            return None
        index = json.loads(index_path.read_text())
        with np.load(arrays_path) as loaded:
            arrays = {name: loaded[name] for name in loaded.files}
        return cls(index, arrays)

    def weather_for(self, order: int) -> dict[str, float] | None:
        """Actual per-match ODI weather for a match, or None (median)."""
        columns = self.index.get("match_weather_columns") or []
        matrix = self.arrays.get("match_weather")
        if not columns or matrix is None or order >= len(matrix):
            return None
        weather = {
            column: float(matrix[order, j])
            for j, column in enumerate(columns)
            if not np.isnan(matrix[order, j])
        }
        if weather.get("wx_available", 0.0) <= 0:
            return None
        return weather

    # -- basic lookups ---------------------------------------------------
    def player_name(self, player_id: str) -> str:
        idx = self.player_index.get(player_id)
        return self.player_names[idx] if idx is not None else player_id

    def match_summary(self, order: int) -> dict[str, Any]:
        match = self.matches[order]
        venue = self.venues[match["venue"]] if match["venue"] >= 0 else [None, None, None]
        return {
            "match_id": match["id"],
            "competition": match["competition"],
            "format": match.get("format", self.match_format),
            "date": match["date"],
            "season": match["season"],
            "event": match.get("event"),
            "venue": venue[1],
            "team1": self.teams[match["team1"]],
            "team2": self.teams[match["team2"]],
            "winner": self.teams[match["winner"]] if match["winner"] >= 0 else None,
            "outcome_result": match["outcome_result"],
            "outcome_by_runs": match["outcome_by_runs"],
            "outcome_by_wickets": match["outcome_by_wickets"],
            "eligible": match["eligible"],
            "innings": [
                {
                    "number": inn["number"],
                    "batting_team": self.teams[inn["batting_team"]],
                    "total": inn["total"],
                    "wickets": inn["wickets"],
                    "legal_balls": inn["legal_balls"],
                    "target": inn["target"],
                }
                for inn in match["innings"]
            ],
        }

    def search(
        self,
        *,
        competition: str | None = None,
        team: str | None = None,
        year: int | None = None,
        query: str | None = None,
        eligible_only: bool = True,
        limit: int = 30,
        offset: int = 0,
    ) -> dict[str, Any]:
        limit = min(max(limit, 1), 100)
        offset = max(offset, 0)
        needle = (query or "").strip().lower()
        hits: list[int] = []
        for order in range(len(self.matches) - 1, -1, -1):  # newest first
            match = self.matches[order]
            if eligible_only and not match["eligible"]:
                continue
            if competition and match["competition"] != competition:
                continue
            if year and self._dates[order].year != year:
                continue
            team1, team2 = self.teams[match["team1"]], self.teams[match["team2"]]
            if team and team not in (team1, team2):
                continue
            if needle:
                haystack = f"{team1} {team2} {match.get('event') or ''} {match['date']}".lower()
                if needle not in haystack:
                    # Player-name search: any squad member matching.
                    names = [
                        self.player_names[i].lower()
                        for i in match["team1_players"] + match["team2_players"]
                        if 0 <= i < len(self.player_names)
                    ]
                    if not any(needle in name for name in names):
                        continue
            hits.append(order)
        page = hits[offset : offset + limit]
        return {
            "total": len(hits),
            "limit": limit,
            "offset": offset,
            "matches": [self.match_summary(order) for order in page],
        }

    def delivery_dict(self, pos: int) -> dict[str, Any]:
        a = self.arrays
        flags = int(a["flags"][pos])
        kinds = [
            self.kinds[int(a[name][pos])] for name in ("kind_1", "kind_2") if int(a[name][pos]) >= 0
        ]
        outs = [
            self.players[int(a[name][pos])]
            for name in ("player_out_1", "player_out_2")
            if int(a[name][pos]) >= 0
        ]
        return {
            "innings_index": int(a["innings"][pos]),
            "over_index": int(a["over"][pos]),
            "striker_id": self.players[int(a["striker"][pos])],
            "non_striker_id": self.players[int(a["non_striker"][pos])],
            "bowler_id": self.players[int(a["bowler"][pos])],
            "runs_batter": int(a["runs_batter"][pos]),
            "runs_extras": int(a["runs_extras"][pos]),
            "runs_total": int(a["runs_total"][pos]),
            "extras_byes": int(a["extras_byes"][pos]),
            "extras_leg_byes": int(a["extras_leg_byes"][pos]),
            "extras_penalty": int(a["extras_penalty"][pos]),
            "is_wide": bool(flags & _FLAG_WIDE),
            "is_no_ball": bool(flags & _FLAG_NO_BALL),
            "is_legal_delivery": bool(flags & _FLAG_LEGAL),
            "is_super_over": bool(flags & _FLAG_SUPER),
            "wicket_count": int(any(k != "retired hurt" for k in kinds)),
            "dismissal_kinds": kinds,
            "players_out_ids": outs,
        }

    def innings_deliveries(self, order: int, innings_number: int) -> list[dict[str, Any]]:
        match = self.matches[order]
        for inn in match["innings"]:
            if inn["number"] == innings_number:
                return [self.delivery_dict(pos) for pos in range(inn["start"], inn["end"])]
        return []

    def detail(self, match_id: str) -> dict[str, Any]:
        order = self.by_id.get(match_id)
        if order is None:
            raise ValueError(f"Unknown match_id {match_id!r}")
        match = self.matches[order]
        summary = self.match_summary(order)
        innings_detail = []
        for inn in match["innings"]:
            deliveries = self.innings_deliveries(order, inn["number"])
            score = wickets = legal = 0
            timeline = []
            overs: dict[int, dict[str, Any]] = {}
            batter_scores: dict[str, dict[str, Any]] = {}
            for i, delivery in enumerate(deliveries):
                score += delivery["runs_total"]
                wicket = any(k != "retired hurt" for k in delivery["dismissal_kinds"])
                wickets += int(wicket)
                legal += int(delivery["is_legal_delivery"])
                timeline.append(
                    {
                        "index": i,
                        "over": delivery["over_index"] + 1,
                        "legal_balls_after": legal,
                        "striker": self.player_name(delivery["striker_id"]),
                        "striker_id": delivery["striker_id"],
                        "bowler": self.player_name(delivery["bowler_id"]),
                        "bowler_id": delivery["bowler_id"],
                        "runs_batter": delivery["runs_batter"],
                        "runs_total": delivery["runs_total"],
                        "is_wide": delivery["is_wide"],
                        "is_no_ball": delivery["is_no_ball"],
                        "wicket": wicket,
                        "dismissal": ", ".join(delivery["dismissal_kinds"]) or None,
                        "score_after": score,
                        "wickets_after": wickets,
                    }
                )
                over_entry = overs.setdefault(
                    delivery["over_index"] + 1,
                    {"over": delivery["over_index"] + 1, "runs": 0, "wickets": 0,
                     "score_after": 0, "wickets_after": 0},
                )  # fmt: skip
                over_entry["runs"] += delivery["runs_total"]
                over_entry["wickets"] += int(wicket)
                over_entry["score_after"] = score
                over_entry["wickets_after"] = wickets
                entry = batter_scores.setdefault(
                    delivery["striker_id"],
                    {"player_id": delivery["striker_id"],
                     "name": self.player_name(delivery["striker_id"]),
                     "runs": 0, "balls": 0, "out": False},
                )  # fmt: skip
                if not delivery["is_wide"]:
                    entry["balls"] += 1
                    entry["runs"] += delivery["runs_batter"]
                for out_id in delivery["players_out_ids"]:
                    out_entry = batter_scores.setdefault(
                        out_id,
                        {"player_id": out_id, "name": self.player_name(out_id),
                         "runs": 0, "balls": 0, "out": False},
                    )  # fmt: skip
                    out_entry["out"] = True
            batting_order, bowling_pool, _plan = _order_and_pool(self, order, inn["number"])
            innings_detail.append(
                {
                    **summary["innings"][len(innings_detail)],
                    "batting_order": [
                        {"player_id": pid, "name": self.player_name(pid)} for pid in batting_order
                    ],
                    "bowling_pool": [
                        {"player_id": pid, "name": self.player_name(pid)} for pid in bowling_pool
                    ],
                    "bowling_team": self.teams[inn["bowling_team"]],
                    "deliveries": timeline,
                    "overs": [overs[k] for k in sorted(overs)],
                    "batter_scores": list(batter_scores.values()),
                }
            )
        return {
            **summary,
            "venue_id": self.venues[match["venue"]][0] if match["venue"] >= 0 else None,
            "toss_winner": self.teams[match["toss_winner"]] if match["toss_winner"] >= 0 else None,
            "toss_decision": match["toss_decision"],
            "innings_detail": innings_detail,
        }

    # -- exact as-of snapshots ------------------------------------------
    def _prefix_end(self, order: int) -> int:
        """Delivery offset where this match's date begins (prior = prefix)."""
        match_date = self._dates[order]
        first = order
        while first > 0 and self._dates[first - 1] == match_date:
            first -= 1
        return int(self._match_start[first])

    def snapshot_bundle(
        self,
        order: int,
        batting_order: list[str] | tuple[str, ...],
        bowling_pool: list[str] | tuple[str, ...],
        batting_team: str,
        bowling_team: str,
        batting_xi: list[str] | tuple[str, ...] | None = None,
        bowling_xi: list[str] | tuple[str, ...] | None = None,
    ) -> SnapshotBundle:
        """Prior-match snapshots as of the match date, exactly.

        Player career/form/matchup aggregates are scanned from the
        encoded prefix (matches strictly before the date); global,
        venue and team aggregates come from the per-match context row
        captured at encode time. A ``_PriorState`` populated with those
        aggregates produces the snapshot dicts, so shrinkage formulas
        are the Milestone 2 ones by construction.
        """
        cache_key = (
            order,
            tuple(batting_order),
            tuple(bowling_pool),
            batting_team,
            bowling_team,
            tuple(batting_xi or ()),
            tuple(bowling_xi or ()),
        )
        cached = self._snapshot_cache.get(cache_key)
        if cached is not None:
            return cached
        match = self.matches[order]
        match_date = self._dates[order]
        end = self._prefix_end(order)
        a = self.arrays
        prior = _PriorState(self.match_format)
        agg = dict(
            zip(
                self.index["context_agg_columns"],
                (float(v) for v in a["context_agg"][order]),
                strict=True,
            )
        )
        prior.global_batter.update(
            {
                k.removeprefix("global_batter_"): agg[k]
                for k in agg
                if k.startswith("global_batter_")
            }
        )
        prior.global_bowler.update(
            {
                k.removeprefix("global_bowler_"): agg[k]
                for k in agg
                if k.startswith("global_bowler_")
            }
        )
        prior.global_scoring.update(
            {
                "legal": agg["global_scoring_legal"],
                "runs": agg["global_scoring_runs"],
                "wickets": agg["global_scoring_wickets"],
            }
        )
        prior.global_par.update(
            {"matches": agg["global_par_matches"], "runs": agg["global_par_runs"]}
        )
        competition = match["competition"]
        venue_id = self.venues[match["venue"]][0] if match["venue"] >= 0 else None
        venue_key = (competition, venue_id)
        prior.venue_matches[venue_key] = int(agg["venue_matches"])
        prior.venue_scoring[venue_key].update(
            {
                "legal": agg["venue_legal"],
                "runs": agg["venue_runs"],
                "wickets": agg["venue_wickets"],
            }
        )
        prior.venue_par[venue_key].update(
            {"matches": agg["venue_par_matches"], "runs": agg["venue_par_runs"]}
        )
        for prefix, team in (("team1", self.teams[match["team1"]]),
                             ("team2", self.teams[match["team2"]])):  # fmt: skip
            key = (competition, team)
            prior.team_matches[key] = int(agg[f"{prefix}_matches"])
            prior.team_batting[key].update(
                {
                    "legal": agg[f"{prefix}_batting_legal"],
                    "runs": agg[f"{prefix}_batting_runs"],
                    "wickets": agg[f"{prefix}_batting_wickets"],
                }
            )
            prior.team_bowling[key].update(
                {
                    "legal": agg[f"{prefix}_bowling_legal"],
                    "runs": agg[f"{prefix}_bowling_runs"],
                    "wickets": agg[f"{prefix}_bowling_wickets"],
                }
            )

        flags = a["flags"][:end]
        non_super = (flags & _FLAG_SUPER) == 0
        wide = (flags & _FLAG_WIDE) != 0
        legal = (flags & _FLAG_LEGAL) != 0
        striker = a["striker"][:end]
        bowler = a["bowler"][:end]
        runs_batter = a["runs_batter"][:end].astype(np.float64)
        runs_total = a["runs_total"][:end].astype(np.float64)
        conceded = (
            runs_total
            - a["extras_byes"][:end]
            - a["extras_leg_byes"][:end]
            - a["extras_penalty"][:end]
        )
        kind1, kind2 = a["kind_1"][:end], a["kind_2"][:end]
        retired = np.array(
            [self.kinds[i] == "retired hurt" if i >= 0 else False for i in range(len(self.kinds))]
        )
        has_retired = np.zeros(end, dtype=bool)
        for kind_arr in (kind1, kind2):
            valid = kind_arr >= 0
            has_retired[valid] |= retired[kind_arr[valid].astype(int)]
        bowler_wicket_kinds = np.array(
            [self.kinds[i] in _BOWLER_WICKET_KINDS for i in range(len(self.kinds))]
        )
        bowler_wicket = np.zeros(end, dtype=bool)
        for kind_arr in (kind1, kind2):
            valid = kind_arr >= 0
            bowler_wicket[valid] |= bowler_wicket_kinds[kind_arr[valid].astype(int)]

        def appearance(player_idx: int) -> None:
            if player_idx < 0:
                return
            offsets = a["player_match_offsets"]
            played = a["player_match_flat"][offsets[player_idx] : offsets[player_idx + 1]]
            prior_orders = [int(o) for o in played if self._dates[int(o)] < match_date]
            player_id = self.players[player_idx]
            prior.player_matches[player_id] = len(prior_orders)
            if prior_orders:
                dates = [self._dates[o] for o in prior_orders]
                prior.player_last_match[player_id] = dates[-1]
                from collections import deque

                prior.player_recent_matches[player_id] = deque(dates)
                # Milestone 14 experience/workload, reconstructed
                # exactly from the encoded prefix. Limited-overs
                # histories only: match end = match date.
                prior.player_first_match[player_id] = dates[0]
                prior.player_last_match_end[player_id] = dates[-1]
                workload = []
                batter_innings = 0
                bowler_innings = 0
                for match_order in prior_orders:
                    start = int(self._match_start[match_order])
                    stop = int(self._match_start[match_order + 1])
                    if stop <= start:
                        workload.append((self._dates[match_order], 0, 0))
                        continue
                    sl = slice(start, stop)
                    match_flags = a["flags"][sl]
                    match_non_super = (match_flags & _FLAG_SUPER) == 0
                    faced = int(
                        (
                            match_non_super
                            & ((match_flags & _FLAG_WIDE) == 0)
                            & (a["striker"][sl] == player_idx)
                        ).sum()
                    )
                    bowled = int(
                        (
                            match_non_super
                            & ((match_flags & _FLAG_LEGAL) != 0)
                            & (a["bowler"][sl] == player_idx)
                        ).sum()
                    )
                    workload.append((self._dates[match_order], faced, bowled))
                    innings_here = a["innings"][sl][match_non_super]
                    batted_mask = (a["striker"][sl] == player_idx) | (
                        a["non_striker"][sl] == player_idx
                    )
                    batter_innings += len(set(innings_here[batted_mask[match_non_super]].tolist()))
                    bowler_innings += len(
                        set(innings_here[(a["bowler"][sl] == player_idx)[match_non_super]].tolist())
                    )
                prior.player_workload[player_id] = workload
                prior.batter_innings_prior[player_id] = batter_innings
                prior.bowler_innings_prior[player_id] = bowler_innings

        batter_ids = list(dict.fromkeys([*batting_order, *(batting_xi or ())]))
        bowler_ids = list(dict.fromkeys([*bowling_pool, *(bowling_xi or ())]))
        for player_id in dict.fromkeys([*batter_ids, *bowler_ids]):
            appearance(self.player_index.get(player_id, -1))

        for player_id in batter_ids:
            idx = self.player_index.get(player_id, -1)
            if idx < 0:
                continue
            mask = non_super & ~wide & (striker == idx)
            positions = np.flatnonzero(mask)
            dismissed = (a["player_out_1"][:end] == idx) | (a["player_out_2"][:end] == idx)
            dismissed = dismissed & ~has_retired
            agg_b = prior.batter[player_id]
            agg_b.update(
                {
                    "balls": float(len(positions)),
                    "runs": float(runs_batter[positions].sum()),
                    "dismissals": float(dismissed[positions].sum()),
                    "dots": float(((runs_batter[positions] == 0) & ~dismissed[positions]).sum()),
                    "fours": float((runs_batter[positions] == 4).sum()),
                    "sixes": float((runs_batter[positions] == 6).sum()),
                }
            )
            form = _RecentWindow(4)
            for pos in positions[-300:]:
                form.append(
                    (
                        float(runs_batter[pos]),
                        float(dismissed[pos]),
                        float(runs_batter[pos] == 0 and not dismissed[pos]),
                        float(runs_batter[pos] in (4, 6)),
                    )
                )
            prior.batter_form[player_id] = form
        for player_id in bowler_ids:
            idx = self.player_index.get(player_id, -1)
            if idx < 0:
                continue
            mask = non_super & (bowler == idx)
            positions = np.flatnonzero(mask)
            agg_w = prior.bowler[player_id]
            agg_w.update(
                {
                    "attempts": float(len(positions)),
                    "legal": float(legal[positions].sum()),
                    "conceded": float(conceded[positions].sum()),
                    "wickets": float(bowler_wicket[positions].sum()),
                    "dots": float((legal[positions] & (runs_total[positions] == 0)).sum()),
                    "fours": float((runs_batter[positions] == 4).sum()),
                    "sixes": float((runs_batter[positions] == 6).sum()),
                    "wides": float(wide[positions].sum()),
                    "no_balls": float(((flags & _FLAG_NO_BALL) != 0)[positions].sum()),
                }
            )
            form = _RecentWindow(5)
            for pos in positions[-300:]:
                form.append(
                    (
                        float(conceded[pos]),
                        float(bowler_wicket[pos]),
                        float(legal[pos] and runs_total[pos] == 0),
                        float(runs_batter[pos] in (4, 6)),
                        float(wide[pos]),
                    )
                )
            prior.bowler_form[player_id] = form
        batter_idx = {pid: self.player_index.get(pid, -1) for pid in batting_order}
        bowler_idx = {pid: self.player_index.get(pid, -1) for pid in bowling_pool}
        pair_mask = (
            non_super
            & ~wide
            & np.isin(striker, [i for i in batter_idx.values() if i >= 0])
            & np.isin(bowler, [i for i in bowler_idx.values() if i >= 0])
        )
        for pos in np.flatnonzero(pair_mask):
            batter_id = self.players[int(striker[pos])]
            bowler_id = self.players[int(bowler[pos])]
            entry = prior.matchup[(batter_id, bowler_id)]
            entry["balls"] += 1
            entry["runs"] += float(runs_batter[pos])
            entry["dismissals"] += float(
                (a["player_out_1"][pos] == striker[pos] or a["player_out_2"][pos] == striker[pos])
                and not has_retired[pos]
            )
        provider = PriorSnapshotProvider(prior, match_date)
        bundle = provider.bundle_for(
            list(batting_order),
            list(bowling_pool),
            venue_id,
            batting_team,
            bowling_team,
            competition_id=competition,
            batting_xi=list(batting_xi) if batting_xi else None,
            bowling_xi=list(bowling_xi) if bowling_xi else None,
        )
        if len(self._snapshot_cache) > 32:
            self._snapshot_cache.clear()
        self._snapshot_cache[cache_key] = bundle
        return bundle


# ---------------------------------------------------------------------------
# Branch state reconstruction and edits
# ---------------------------------------------------------------------------


@dataclass
class InningsSetup:
    context: InningsContext
    deliveries: list[dict[str, Any]]
    batting_team: str
    bowling_team: str


def _order_and_pool(
    store: HistoryStore, order: int, innings_number: int
) -> tuple[list[str], list[str], tuple[str | None, ...]]:
    match = store.matches[order]
    deliveries = store.innings_deliveries(order, innings_number)
    batting_team_idx = next(
        inn["batting_team"] for inn in match["innings"] if inn["number"] == innings_number
    )
    batting_squad = (
        match["team1_players"] if batting_team_idx == match["team1"] else match["team2_players"]
    )
    bowling_squad = (
        match["team2_players"] if batting_team_idx == match["team1"] else match["team1_players"]
    )
    batting_order: list[str] = []
    for delivery in deliveries:
        for pid in (delivery["striker_id"], delivery["non_striker_id"]):
            if pid not in batting_order:
                batting_order.append(pid)
    for idx in batting_squad:
        if idx >= 0 and store.players[idx] not in batting_order:
            batting_order.append(store.players[idx])
    pool: list[str] = []
    plan: list[str | None] = []
    for over in range(FORMAT_OVERS[store.match_format]):
        over_rows = [d for d in deliveries if d["over_index"] == over]
        plan.append(over_rows[0]["bowler_id"] if over_rows else None)
        for delivery in over_rows:
            if delivery["bowler_id"] not in pool:
                pool.append(delivery["bowler_id"])
    for idx in bowling_squad:
        if idx >= 0 and store.players[idx] not in pool:
            pool.append(store.players[idx])
    return batting_order[:11], pool, tuple(plan)


def innings_setup(
    store: HistoryStore,
    order: int,
    innings_number: int,
    *,
    batting_order: list[str] | None = None,
    bowling_plan: tuple[str | None, ...] | None = None,
    target_runs: int | None = None,
) -> InningsSetup:
    match = store.matches[order]
    inn = next(i for i in match["innings"] if i["number"] == innings_number)
    batting_team = store.teams[inn["batting_team"]]
    bowling_team = store.teams[inn["bowling_team"]]
    actual_order, pool, actual_plan = _order_and_pool(store, order, innings_number)
    order_list = batting_order or actual_order
    # Actual XIs from the encoded squads (first 11 listed), known.
    batting_squad = (
        match["team1_players"] if inn["batting_team"] == match["team1"] else match["team2_players"]
    )
    bowling_squad = (
        match["team2_players"] if inn["batting_team"] == match["team1"] else match["team1_players"]
    )
    batting_xi = [store.players[i] for i in batting_squad[:11] if i >= 0]
    bowling_xi = [store.players[i] for i in bowling_squad[:11] if i >= 0]
    snapshot = store.snapshot_bundle(
        order,
        order_list,
        pool,
        batting_team,
        bowling_team,
        batting_xi=batting_xi,
        bowling_xi=bowling_xi,
    )
    venue_id = store.venues[match["venue"]][0] if match["venue"] >= 0 else None
    context = InningsContext(
        batting_team=batting_team,
        bowling_team=bowling_team,
        competition=match["competition"],
        batting_order=tuple(order_list),
        bowling_pool=tuple(pool),
        venue_id=venue_id,
        season_start_year=int(str(match["season"])[:4]),
        rules_version=match["rules_version"],
        toss_decision=match["toss_decision"],
        batting_team_won_toss=(
            match["toss_winner"] >= 0 and store.teams[match["toss_winner"]] == batting_team
        ),
        innings_number=innings_number,
        target_runs=target_runs if target_runs is not None else inn["target"],
        total_legal_balls=FORMAT_OVERS[store.match_format] * 6,
        max_bowler_overs=FORMAT_MAX_BOWLER_OVERS[store.match_format],
        match_format=store.match_format,
        bowling_plan=bowling_plan if bowling_plan is not None else actual_plan,
        bowler_priority=tuple(pool),
        batting_xi=tuple(batting_xi),
        bowling_xi=tuple(bowling_xi),
        batting_xi_known=True,
        bowling_xi_known=True,
        snapshot=snapshot,
        match_id=match["id"],
        match_date=match["date"],
        weather=store.weather_for(order) if store.match_format == "ODI" else None,
    )
    return InningsSetup(
        context=context,
        deliveries=store.innings_deliveries(order, innings_number),
        batting_team=batting_team,
        bowling_team=bowling_team,
    )


def _event_for(
    delivery: dict[str, Any], next_delivery: dict[str, Any] | None
) -> dict[str, np.ndarray]:
    kinds = delivery["dismissal_kinds"]
    outs = delivery["players_out_ids"]
    striker_dismissed = delivery["striker_id"] in outs and "retired hurt" not in kinds
    non_striker_dismissed = delivery["non_striker_id"] in outs and "retired hurt" not in kinds
    wicket = any(k != "retired hurt" for k in kinds)
    legal_before = delivery.get("_legal_before", 0)
    over_end = delivery["is_legal_delivery"] and legal_before % 6 == 5
    parity = bool(
        (delivery["runs_batter"] + delivery["extras_byes"] + delivery["extras_leg_byes"]) % 2
    )
    if next_delivery is None or wicket:
        crossed = parity
        if next_delivery is not None and wicket:
            # Dismissed batter replaced; the survivor's end tells crossing.
            survivor = delivery["non_striker_id"] if striker_dismissed else delivery["striker_id"]
            if survivor in (next_delivery["striker_id"], next_delivery["non_striker_id"]):
                crossed = (next_delivery["striker_id"] == survivor) == over_end
                if striker_dismissed:
                    crossed = not crossed if not over_end else crossed
    else:
        crossed = (next_delivery["striker_id"] == delivery["non_striker_id"]) != over_end
    conceded = (
        delivery["runs_total"]
        - delivery["extras_byes"]
        - delivery["extras_leg_byes"]
        - delivery["extras_penalty"]
    )
    values = {
        "runs_total": delivery["runs_total"],
        "runs_batter": delivery["runs_batter"],
        "runs_extras": delivery["runs_extras"],
        "conceded": conceded,
        "legal": int(delivery["is_legal_delivery"]),
        "wide": int(delivery["is_wide"]),
        "no_ball": int(delivery["is_no_ball"]),
        "wicket": int(wicket),
        "bowler_wicket": int(any(k in _BOWLER_WICKET_KINDS for k in kinds)),
        "striker_dismissed": int(striker_dismissed),
        "non_striker_dismissed": int(non_striker_dismissed),
        "crossed": int(crossed),
    }
    return {name: np.array([value], dtype=np.int16) for name, value in values.items()}


def _outcome_class(delivery: dict[str, Any]) -> int:
    if delivery["is_wide"]:
        outcome = "wide"
    elif delivery["is_no_ball"]:
        outcome = "no_ball"
    elif any(k != "retired hurt" for k in delivery["dismissal_kinds"]):
        outcome = "wicket"
    else:
        outcome = str(min(delivery["runs_total"], 6))
    return int(encode_outcomes([outcome])[0])


def _recent_histories(
    deliveries: list[dict[str, Any]], context: InningsContext
) -> tuple[dict[int, list[tuple[int, int, int]]], dict[str, list[tuple[int, int, int]]]]:
    batter_recent: dict[int, list[tuple[int, int, int]]] = {}
    bowler_recent: dict[str, list[tuple[int, int, int]]] = {}
    order_index = {pid: i for i, pid in enumerate(context.batting_order)}
    for delivery in deliveries:
        if not delivery["is_wide"] and delivery["striker_id"] in order_index:
            dismissed = delivery["striker_id"] in delivery["players_out_ids"]
            batter_recent.setdefault(order_index[delivery["striker_id"]], []).append(
                (
                    delivery["runs_batter"],
                    int(delivery["runs_batter"] in (4, 6)),
                    int(delivery["runs_batter"] == 0 and not dismissed),
                )
            )
        conceded = (
            delivery["runs_total"]
            - delivery["extras_byes"]
            - delivery["extras_leg_byes"]
            - delivery["extras_penalty"]
        )
        bowler_recent.setdefault(delivery["bowler_id"], []).append(
            (
                conceded,
                int(any(k in _BOWLER_WICKET_KINDS for k in delivery["dismissal_kinds"])),
                int(delivery["is_legal_delivery"] and delivery["runs_total"] == 0),
            )
        )
    return (
        {pos: entries[-12:] for pos, entries in batter_recent.items()},
        {pid: entries[-12:] for pid, entries in bowler_recent.items()},
    )


def _extract_initial(
    state: SimulationState, context: InningsContext, deliveries: list[dict[str, Any]]
) -> InitialState:
    batter_fields = ("balls", "runs", "fours", "sixes", "dots")
    bowler_fields = (
        "attempts", "legal", "conceded", "wickets", "dots", "fours", "sixes",
        "wides", "no_balls",
    )  # fmt: skip
    batter_figures = {
        pos: {name: int(state.batter_fig[0, pos, j]) for j, name in enumerate(batter_fields)}
        for pos in range(len(context.batting_order))
        if state.batter_fig[0, pos, 0] > 0
    }
    bowler_figures: dict[str, dict[str, int]] = {}
    spell: dict[str, int] = {}
    overs_since: dict[str, int | None] = {}
    for idx, bowler_id in enumerate(context.bowling_pool):
        if state.bowler_fig[0, idx, 0] > 0:
            bowler_figures[bowler_id] = {
                name: int(state.bowler_fig[0, idx, j]) for j, name in enumerate(bowler_fields)
            }
            spell[bowler_id] = int(state.bowler_spell_legal[0, idx])
            since = int(state.bowler_overs_since[0, idx])
            overs_since[bowler_id] = None if since < 0 else since
    legal_balls = int(state.legal_balls[0])
    current_bowler = None
    previous_bowler = None
    if deliveries:
        last = deliveries[-1]
        current_over = legal_balls // 6
        if (
            legal_balls > 0
            and legal_balls % 6 == 0
            and last["is_legal_delivery"]
            and last["over_index"] == current_over - 1
        ):
            # Exactly at an over break.
            previous_bowler = last["bowler_id"]
        else:
            # Mid-over, or extras already bowled in the current over
            # (legal_balls still on the boundary): last bowler is current.
            if last["over_index"] == current_over:
                current_bowler = last["bowler_id"]
            for delivery in reversed(deliveries):
                if delivery["over_index"] < current_over:
                    previous_bowler = delivery["bowler_id"]
                    break
    batter_recent, bowler_recent = _recent_histories(deliveries, context)
    order_index = {pid: i for i, pid in enumerate(context.batting_order)}
    pool_index = {pid: i for i, pid in enumerate(context.bowling_pool)}
    sequence = []
    legal = 0
    for delivery in deliveries:
        sequence.append(
            {
                "outcome": OUTCOME_CLASSES[_outcome_class(delivery)],
                "runs_total": delivery["runs_total"],
                "wicket": any(k != "retired hurt" for k in delivery["dismissal_kinds"]),
                "legal": delivery["is_legal_delivery"],
                "striker_pos": order_index.get(delivery["striker_id"], 0),
                "bowler_id": delivery["bowler_id"],
                "phase": phase_for_over(delivery["over_index"], context.match_format or "T20"),
            }
        )
        legal += int(delivery["is_legal_delivery"])
        _ = pool_index, legal
    return InitialState(
        score=int(state.score[0]),
        wickets=int(state.wickets[0]),
        legal_balls=legal_balls,
        striker_pos=int(state.striker_pos[0]),
        non_striker_pos=int(state.non_striker_pos[0]),
        next_batter_pos=int(state.next_batter_pos[0]),
        batter_figures=batter_figures,
        bowler_figures=bowler_figures,
        partnership_runs=int(state.partnership_runs[0]),
        partnership_balls=int(state.partnership_balls[0]),
        current_bowler_id=current_bowler,
        previous_bowler_id=previous_bowler,
        bowler_spell_legal_balls=spell,
        bowler_overs_since_last_bowled=overs_since,
        batter_recent=batter_recent,
        bowler_recent=bowler_recent,
        sequence=sequence[-12:],
    )


def branch_initial(
    setup: InningsSetup, branch_index: int
) -> tuple[InitialState, list[dict[str, Any]]]:
    """Replay actual deliveries up to ``branch_index`` through the engine.

    Returns the exact simulator initial state at the branch (figures,
    recent histories, GRU sequence, partnership, bowler spell) and the
    replayed delivery list.
    """
    deliveries = setup.deliveries[:branch_index]
    state = SimulationState([setup.context], [1], [InitialState()])
    legal = 0
    for i, delivery in enumerate(deliveries):
        delivery = {**delivery, "_legal_before": legal}
        nxt = setup.deliveries[i + 1] if i + 1 < len(setup.deliveries) else None
        state.ensure_bowler(np.array([0]))
        state.apply_events(
            np.array([0]),
            np.array([_outcome_class(delivery)]),
            _event_for(delivery, nxt),
        )
        legal += int(delivery["is_legal_delivery"])
    return _extract_initial(state, setup.context, deliveries), deliveries


def _apply_forced(
    setup: InningsSetup,
    initial: InitialState,
    deliveries: list[dict[str, Any]],
    forced: dict[str, Any],
) -> InitialState:
    state = SimulationState([setup.context], [1], [initial])
    forced = {**forced, "_legal_before": initial.legal_balls}
    state.ensure_bowler(np.array([0]))
    state.apply_events(np.array([0]), np.array([_outcome_class(forced)]), _event_for(forced, None))
    return _extract_initial(state, setup.context, [*deliveries, forced])


@dataclass
class Branch:
    """One side of the comparison: context + initial state + label."""

    context: InningsContext
    initial: InitialState
    description: str


def _dismiss_at_branch(setup: InningsSetup, initial: InitialState, player_id: str) -> InitialState:
    order = list(setup.context.batting_order)
    if player_id not in order:
        raise ValueError(f"{player_id} is not in the batting order")
    pos = order.index(player_id)
    if pos not in (initial.striker_pos, initial.non_striker_pos):
        raise ValueError("Only a batter at the crease can be dismissed at the branch point")
    if initial.wickets >= 9:
        raise ValueError("Cannot dismiss a batter with nine wickets already down at the branch")
    edited = replace(
        initial,
        wickets=initial.wickets + 1,
        partnership_runs=0,
        partnership_balls=0,
        batter_figures={k: dict(v) for k, v in initial.batter_figures.items()},
    )
    replacement = initial.next_batter_pos
    if replacement >= len(order):
        raise ValueError("No batter remains to replace the dismissed batter")
    if pos == initial.striker_pos:
        edited.striker_pos = replacement
    else:
        edited.non_striker_pos = replacement
    edited.next_batter_pos = replacement + 1
    return edited


def build_branches(
    store: HistoryStore,
    order: int,
    innings_number: int,
    branch_index: int,
    edit: dict[str, Any],
) -> tuple[Branch, Branch, dict[str, Any]]:
    """Unedited and edited branches for the branch innings.

    Edit types: ``dismiss_batter`` (at branch), ``dismiss_batter_at_score``,
    ``flip_outcome`` (replace the branch delivery), ``change_target``,
    ``swap_batting_order`` (not-yet-batted positions), ``change_bowler_over``.
    Returns (unedited, edited, info) where info carries the resolved
    branch index and a human-readable edit description.
    """
    setup = innings_setup(store, order, innings_number)
    deliveries = setup.deliveries
    edit_type = edit.get("type")
    info: dict[str, Any] = {"edit_type": edit_type}

    if edit_type == "dismiss_batter_at_score":
        player_id = edit.get("player_id")
        score = int(edit.get("score", -1))
        if not player_id or score < 0:
            raise ValueError("dismiss_batter_at_score needs player_id and score")
        runs = 0
        found = None
        for i, delivery in enumerate(deliveries):
            if delivery["striker_id"] == player_id and not delivery["is_wide"]:
                runs += delivery["runs_batter"]
                if runs >= score:
                    found = i + 1
                    break
            if player_id in delivery["players_out_ids"]:
                break
        if found is None:
            raise ValueError(
                f"{store.player_name(player_id)} never reached {score} in this innings "
                f"(scored {runs})"
            )
        branch_index = found
        initial, _ = branch_initial(setup, branch_index)
        edited_initial = _dismiss_at_branch(setup, initial, player_id)
        info.update(
            branch_index=branch_index,
            description=(
                f"{store.player_name(player_id)} dismissed on {runs} "
                f"(branch after delivery {branch_index})"
            ),
        )
        return (
            Branch(setup.context, initial, "unedited"),
            Branch(setup.context, edited_initial, info["description"]),
            info,
        )

    if not 0 <= branch_index < len(deliveries):
        raise ValueError(
            f"branch_index must be between 0 and {len(deliveries) - 1} for this innings"
        )
    initial, replayed = branch_initial(setup, branch_index)
    info["branch_index"] = branch_index

    if edit_type == "dismiss_batter":
        player_id = edit.get("player_id")
        if not player_id:
            player_id = setup.context.batting_order[initial.striker_pos]
        edited_initial = _dismiss_at_branch(setup, initial, player_id)
        info["description"] = f"{store.player_name(player_id)} dismissed at the branch point"
        return (
            Branch(setup.context, initial, "unedited"),
            Branch(setup.context, edited_initial, info["description"]),
            info,
        )
    if edit_type == "flip_outcome":
        actual = deliveries[branch_index]
        to_runs = edit.get("to_runs")
        if to_runs is None:
            to_runs = 0 if actual["runs_batter"] in (4, 6) else 4
        to_runs = int(to_runs)
        if to_runs not in (0, 1, 2, 3, 4, 6):
            raise ValueError("to_runs must be one of 0, 1, 2, 3, 4, 6")
        if actual["is_wide"] or actual["is_no_ball"] or actual["dismissal_kinds"]:
            raise ValueError(
                "flip_outcome needs a legal delivery without a dismissal at the branch"
            )
        expected = edit.get("expected_from")
        if expected is not None and int(expected) != actual["runs_batter"]:
            raise ValueError(
                f"Branch delivery actually scored {actual['runs_batter']} off the bat, "
                f"not {expected}; pick the delivery you mean"
            )
        if to_runs == actual["runs_batter"]:
            raise ValueError("Edited outcome is the same as the actual outcome")
        forced_actual = dict(actual)
        forced_edited = {
            **actual,
            "runs_batter": to_runs,
            "runs_total": to_runs + actual["runs_extras"],
            "dismissal_kinds": [],
            "players_out_ids": [],
        }
        unedited_initial = _apply_forced(setup, initial, replayed, forced_actual)
        edited_initial = _apply_forced(setup, initial, replayed, forced_edited)
        info["description"] = (
            f"Delivery {branch_index + 1} ({store.player_name(actual['striker_id'])} off "
            f"{store.player_name(actual['bowler_id'])}): {actual['runs_batter']} runs "
            f"becomes {to_runs}"
        )
        return (
            Branch(setup.context, unedited_initial, "unedited (actual delivery forced)"),
            Branch(setup.context, edited_initial, info["description"]),
            info,
        )
    if edit_type == "change_target":
        if innings_number != 2:
            raise ValueError("change_target only applies in the chase (innings 2)")
        target = int(edit.get("target_runs", 0))
        if target <= initial.score:
            raise ValueError(f"Target {target} is not above the branch score {initial.score}")
        edited_context = replace(setup.context, target_runs=target)
        info["description"] = f"Target changed from {setup.context.target_runs} to {target}"
        return (
            Branch(setup.context, initial, "unedited"),
            Branch(edited_context, initial, info["description"]),
            info,
        )
    if edit_type == "swap_batting_order":
        first, second = edit.get("player_id"), edit.get("other_player_id")
        order_list = list(setup.context.batting_order)
        if first not in order_list or second not in order_list:
            raise ValueError("Both players must be in the batting order")
        pos_a, pos_b = order_list.index(first), order_list.index(second)
        if min(pos_a, pos_b) < initial.next_batter_pos:
            raise ValueError(
                "swap_batting_order only swaps batters who have not batted yet "
                f"(positions {initial.next_batter_pos + 1} onwards at this branch)"
            )
        order_list[pos_a], order_list[pos_b] = order_list[pos_b], order_list[pos_a]
        edited_setup = innings_setup(
            store, order, innings_number, batting_order=order_list,
            target_runs=setup.context.target_runs,
        )  # fmt: skip
        info["description"] = (
            f"Batting order: {store.player_name(first)} and "
            f"{store.player_name(second)} swap positions {pos_a + 1} and {pos_b + 1}"
        )
        return (
            Branch(setup.context, initial, "unedited"),
            Branch(edited_setup.context, initial, info["description"]),
            info,
        )
    if edit_type == "change_bowler_over":
        over = int(edit.get("over", 0))
        bowler_id = edit.get("bowler_id")
        scheduled = FORMAT_OVERS[store.match_format]
        if not 1 <= over <= scheduled or not bowler_id:
            raise ValueError(f"change_bowler_over needs over (1-{scheduled}) and bowler_id")
        if bowler_id not in setup.context.bowling_pool:
            raise ValueError("Bowler is not in this innings' bowling pool")
        current_over = initial.legal_balls // 6
        if over - 1 < current_over or (over - 1 == current_over and initial.legal_balls % 6):
            raise ValueError("Can only change the bowler for a future over")
        plan = list(setup.context.bowling_plan or (None,) * scheduled)
        plan = (plan + [None] * scheduled)[:scheduled]
        plan[over - 1] = bowler_id
        edited_context = replace(setup.context, bowling_plan=tuple(plan))
        # Validate allocation/consecutive rules against branch figures.
        initial_legal = {pid: fig.get("legal", 0) for pid, fig in initial.bowler_figures.items()}
        try:
            bowling_schedule(
                edited_context,
                initial_legal,
                current_over,
                initial.previous_bowler_id,
                current_bowler_id=initial.current_bowler_id,
            )
        except ValueError as exc:
            raise ValueError(f"Edited bowling plan is not legal: {exc}") from exc
        actual_bowler = setup.context.bowling_plan[over - 1] if setup.context.bowling_plan else None
        info["description"] = (
            f"{store.player_name(bowler_id)} bowls over {over} "
            f"(actually {store.player_name(actual_bowler) if actual_bowler else 'not bowled'})"
        )
        return (
            Branch(setup.context, initial, "unedited"),
            Branch(edited_context, initial, info["description"]),
            info,
        )
    raise ValueError(
        f"Unknown edit type {edit_type!r}; supported: dismiss_batter, "
        "dismiss_batter_at_score, flip_outcome, change_target, "
        "swap_batting_order, change_bowler_over"
    )


# ---------------------------------------------------------------------------
# Paired simulation with common random numbers
# ---------------------------------------------------------------------------


def simulate_paired(
    contexts: list[InningsContext],
    initials: list[InitialState],
    predictor: Any,
    event_table: EventTable,
    n_sims: int,
    seed: int,
    *,
    target_overrides: list[np.ndarray | None] | None = None,
    common_random_numbers: bool = True,
) -> list[dict[str, np.ndarray]]:
    """Simulate each context ``n_sims`` times with paired random streams.

    Simulation ``i`` of every context draws from uniforms indexed by
    (step, i): the same stream drives each branch, so outcomes differ
    only where the edit changes the state or probabilities. With
    ``common_random_numbers=False`` each context gets an independent
    stream (used by tests to measure the variance reduction).
    """
    rng = np.random.default_rng(seed)
    state = SimulationState(contexts, [n_sims] * len(contexts), initials)
    if target_overrides is not None:
        override = np.full(state.n, np.nan)
        for ctx_idx, values in enumerate(target_overrides):
            if values is not None:
                rows = state.context_idx == ctx_idx
                override[rows] = values
        state.target_override = override
    if hasattr(predictor, "prepare"):
        predictor.prepare(contexts)
    step = 0
    while True:
        active = np.flatnonzero(state.active)
        if len(active) == 0:
            break
        state.ensure_bowler(active)
        probabilities = predictor.predict(state, active)
        if common_random_numbers:
            pair_index = active % n_sims
            # Regenerate the step's stream deterministically: same
            # uniforms for pair i in every context, fresh each step.
            step_rng = np.random.default_rng(np.random.SeedSequence([seed, step]))
            class_uniforms = step_rng.random(n_sims)[pair_index]
            event_uniforms = step_rng.random(n_sims)[pair_index]
        else:
            class_uniforms = rng.random(len(active))
            event_uniforms = rng.random(len(active))
        cumulative = np.cumsum(probabilities, axis=1)
        classes = np.minimum(
            (class_uniforms[:, None] >= cumulative).sum(axis=1), len(OUTCOME_CLASSES) - 1
        )
        events = event_table.sample_with_uniforms(classes, event_uniforms)
        state.apply_events(active, classes, events)
        step += 1
        if step > 400:  # pragma: no cover - extras cannot loop forever in practice
            break
    results = []
    for ctx_idx, context in enumerate(contexts):
        rows = state.context_idx == ctx_idx
        target = (
            state.target_override[rows]
            if state.target_override is not None
            else np.full(n_sims, np.nan)
        )
        if np.all(np.isnan(target)):
            target = np.full(
                n_sims,
                float(context.target_runs) if context.target_runs is not None else np.nan,
            )
        results.append(
            {
                "score": state.score[rows].astype(np.float64),
                "wickets": state.wickets[rows].astype(np.float64),
                "legal_balls": state.legal_balls[rows].astype(np.float64),
                "target": target,
            }
        )
    return results


def _win_outcomes(result: dict[str, np.ndarray]) -> np.ndarray:
    """+1 batting team wins, 0 tie, -1 batting team loses (chase)."""
    score, target = result["score"], result["target"]
    return np.where(score >= target, 1, np.where(score == target - 1, 0, -1))


def _branch_summary(
    result: dict[str, np.ndarray], batting_team: str, other_team: str
) -> dict[str, Any]:
    outcomes = _win_outcomes(result)
    summary: dict[str, Any] = {
        "total": summarise_distribution(result["score"]),
        "wickets": summarise_distribution(result["wickets"]),
    }
    if not np.all(np.isnan(result["target"])):
        summary["win_probability"] = {
            batting_team: float((outcomes == 1).mean()),
            "tie": float((outcomes == 0).mean()),
            other_team: float((outcomes == -1).mean()),
        }
    return summary


def _paired_delta(
    unedited: dict[str, np.ndarray],
    edited: dict[str, np.ndarray],
    batting_team: str,
) -> dict[str, Any]:
    total_delta = edited["score"] - unedited["score"]
    delta: dict[str, Any] = {
        "total_runs": summarise_distribution(total_delta),
        "probability_edited_total_higher": float((total_delta > 0).mean()),
        "probability_edited_total_equal": float((total_delta == 0).mean()),
    }
    if not np.all(np.isnan(unedited["target"])):
        win_u = (_win_outcomes(unedited) == 1).astype(np.float64)
        win_e = (_win_outcomes(edited) == 1).astype(np.float64)
        paired = win_e - win_u
        se = float(paired.std(ddof=1) / np.sqrt(len(paired))) if len(paired) > 1 else 0.0
        delta["win_probability"] = {
            "team": batting_team,
            "mean_change": float(paired.mean()),
            "standard_error": se,
            "ci95": [float(paired.mean() - 1.96 * se), float(paired.mean() + 1.96 * se)],
            "probability_result_flips": float((paired != 0).mean()),
        }
    return delta


# ---------------------------------------------------------------------------
# Particle-filter conditions from balls before the branch
# ---------------------------------------------------------------------------


def conditions_before_branch(
    store: HistoryStore,
    order: int,
    innings_number: int,
    branch_index: int,
    predictor: Any,
    n_sims: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Posterior latent factors given actual balls before the branch.

    Replays each pre-branch delivery through the predictor (exact
    point-in-time features via branch reconstruction) and updates the
    particle filter predict-before-update, transitioning across the
    innings break when branching in innings 2. Returns one factor pair
    per simulation (shared by both branches) and a summary. When the
    filter is disabled by environment, factors are zero (prior mean).
    """
    if not particle_filter_enabled(store.match_format):
        return np.zeros((n_sims, 2)), {
            "enabled": False,
            "balls_observed": 0,
            "note": "Particle filter disabled by CRICKET_PARTICLE_FILTER=0; "
            "conditions use the prior mean.",
        }
    pf = ParticleFilter(n_particles=particle_count(), seed=seed, match_format=store.match_format)
    balls = 0
    for innings in range(1, innings_number + 1):
        if innings > 1:
            pf.transition_innings()
        setup = innings_setup(store, order, innings)
        upto = branch_index if innings == innings_number else len(setup.deliveries)
        if hasattr(predictor, "prepare"):
            predictor.prepare([setup.context])
        # Incremental replay: one state, predict-before-update per ball,
        # then force the actual delivery. Same states as branch_initial
        # at every index, without the O(n^2) prefix replays.
        state = SimulationState([setup.context], [1], [InitialState()])
        legal = 0
        for i in range(upto):
            delivery = {**setup.deliveries[i], "_legal_before": legal}
            nxt = setup.deliveries[i + 1] if i + 1 < len(setup.deliveries) else None
            state.ensure_bowler(np.array([0]))
            probabilities = predictor.predict(state, np.array([0]))[0]
            pf.update(probabilities, _outcome_class(delivery))
            state.apply_events(
                np.array([0]),
                np.array([_outcome_class(delivery)]),
                _event_for(delivery, nxt),
            )
            legal += int(delivery["is_legal_delivery"])
            balls += 1
    factors = pf.sample_factors(n_sims, seed=seed + 7919)
    summary = pf.summary().to_dict()
    summary.update(
        enabled=True,
        balls_observed=balls,
        note="Conditions inferred from the actual balls before the branch "
        "(particle filter posterior); the same sampled conditions drive "
        "both branches.",
    )
    return factors, summary


# ---------------------------------------------------------------------------
# Whole-match what-if run
# ---------------------------------------------------------------------------


def run_whatif(
    store: HistoryStore,
    predictor: Any,
    event_table: EventTable,
    *,
    match_id: str,
    innings_number: int,
    branch_index: int,
    edit: dict[str, Any],
    n_sims: int = 2000,
    seed: int = 20261228,
    dp_max_balls_left: int = 12,
    exact_dp_enabled: bool = True,
) -> dict[str, Any]:
    order = store.by_id.get(match_id)
    if order is None:
        raise ValueError(f"Unknown match_id {match_id!r}")
    match = store.matches[order]
    if not match["eligible"]:
        raise ValueError(
            "This match is not eligible for what-if simulation (needs two full "
            f"{FORMAT_OVERS[store.match_format]}-over innings with an unrevised "
            "target, a result or tie, and no retired-hurt/not-out; "
            "rain-shortened/DLS matches are excluded)"
        )
    if innings_number not in (1, 2):
        raise ValueError("innings must be 1 or 2")
    n_sims = min(max(int(n_sims), 100), 5000)
    unedited, edited, info = build_branches(store, order, innings_number, branch_index, edit)
    branch_index = int(info["branch_index"])
    setup = innings_setup(store, order, innings_number)
    batting_team, bowling_team = setup.batting_team, setup.bowling_team

    factors, conditions = conditions_before_branch(
        store, order, innings_number, branch_index, predictor, n_sims, seed
    )
    factored = (
        FactorPredictor(predictor, np.vstack([factors, factors]), store.match_format)
        if conditions["enabled"]
        else predictor
    )

    branch_results = simulate_paired(
        [unedited.context, edited.context],
        [unedited.initial, edited.initial],
        factored,
        event_table,
        n_sims,
        seed,
    )
    chase_results: list[dict[str, np.ndarray]] | None = None
    chase_batting, chase_bowling = batting_team, bowling_team
    if innings_number == 1:
        # Simulate the chase per branch with per-sim targets; conditions
        # transition across the break with shared noise (CRN).
        chase_setup = innings_setup(store, order, 2)
        chase_batting, chase_bowling = chase_setup.batting_team, chase_setup.bowling_team
        if conditions["enabled"]:
            _loadings, prior_sd, drift_sd, _enabled = format_constants(store.match_format)
            rng = np.random.default_rng(seed + 104729)
            drift = rng.normal(0.0, drift_sd, size=(n_sims, 1))
            redraw = rng.normal(0.0, prior_sd[1], size=(n_sims, 1))
            chase_factors = np.hstack([factors[:, :1] + drift, redraw])
            chase_predictor: Any = FactorPredictor(
                predictor, np.vstack([chase_factors, chase_factors]), store.match_format
            )
        else:
            chase_predictor = predictor
        targets = [branch_results[0]["score"] + 1, branch_results[1]["score"] + 1]
        chase_results = simulate_paired(
            [chase_setup.context, chase_setup.context],
            [InitialState(), InitialState()],
            chase_predictor,
            event_table,
            n_sims,
            seed + 1,
            target_overrides=targets,
        )

    def headline(result: dict[str, np.ndarray]) -> dict[str, Any]:
        return _branch_summary(result, chase_batting, chase_bowling)

    if chase_results is not None:
        win_source = chase_results
        total_source = branch_results
    else:
        win_source = branch_results
        total_source = branch_results
    unedited_summary = headline(win_source[0])
    edited_summary = headline(win_source[1])
    if chase_results is not None:
        unedited_summary["innings1_total"] = summarise_distribution(total_source[0]["score"])
        edited_summary["innings1_total"] = summarise_distribution(total_source[1]["score"])
        unedited_summary["total"] = unedited_summary["innings1_total"]
        edited_summary["total"] = edited_summary["innings1_total"]
    delta = _paired_delta(win_source[0], win_source[1], chase_batting)
    if chase_results is not None:
        delta["innings1_total_runs"] = summarise_distribution(
            total_source[1]["score"] - total_source[0]["score"]
        )
        delta["total_runs"] = delta["innings1_total_runs"]

    chase_method = "monte-carlo"
    dp_info: dict[str, Any] | None = None
    balls_left = unedited.context.total_legal_balls - unedited.initial.legal_balls
    if (
        exact_dp_enabled
        and innings_number == 2
        and 0 < balls_left <= dp_max_balls_left
        and unedited.initial.wickets < 10
    ):
        from cricket_predictor.simulator.dp import chase_win_probability_exact

        mean_factor = factors.mean(axis=0) if conditions["enabled"] else np.zeros(2)
        dp_predictor = FactorPredictor(predictor, mean_factor, store.match_format)
        dp_results = []
        for branch in (unedited, edited):
            if hasattr(dp_predictor, "prepare"):
                dp_predictor.prepare([branch.context])
            dp_results.append(
                chase_win_probability_exact(
                    branch.context, dp_predictor, event_table, branch.initial
                )
            )
        for summary, dp in zip((unedited_summary, edited_summary), dp_results, strict=True):
            summary["win_probability"] = {
                batting_team: dp.win,
                "tie": dp.tie,
                bowling_team: dp.loss,
            }
        chase_method = "exact-dp"
        dp_info = {
            "discarded_mass": [dp.discarded_mass for dp in dp_results],
            "states": [dp.peak_states for dp in dp_results],
            "conditions": "posterior-mean" if conditions["enabled"] else "prior-mean",
            "note": "Headline win probabilities are exact DP over aggregated "
            "states at the mean conditions factor; the paired delta remains "
            "Monte Carlo with common random numbers.",
        }

    winner = store.teams[match["winner"]] if match["winner"] >= 0 else None
    actual = {
        "winner": winner,
        "outcome_result": match["outcome_result"],
        "outcome_by_runs": match["outcome_by_runs"],
        "outcome_by_wickets": match["outcome_by_wickets"],
        "innings": [
            {
                "number": inn["number"],
                "batting_team": store.teams[inn["batting_team"]],
                "total": inn["total"],
                "wickets": inn["wickets"],
                "target": inn["target"],
            }
            for inn in match["innings"]
        ],
    }
    branch_delivery = (
        setup.deliveries[branch_index] if branch_index < len(setup.deliveries) else None
    )
    return {
        "match_id": match_id,
        "competition": match["competition"],
        "format": store.match_format,
        "date": match["date"],
        "innings": innings_number,
        "branch_index": branch_index,
        "branch_state": {
            "score": unedited.initial.score,
            "wickets": unedited.initial.wickets,
            "legal_balls": unedited.initial.legal_balls,
            "striker": store.player_name(setup.context.batting_order[unedited.initial.striker_pos]),
            "non_striker": store.player_name(
                setup.context.batting_order[unedited.initial.non_striker_pos]
            ),
            "next_delivery": (
                {
                    "striker": store.player_name(branch_delivery["striker_id"]),
                    "bowler": store.player_name(branch_delivery["bowler_id"]),
                    "runs_batter": branch_delivery["runs_batter"],
                    "runs_total": branch_delivery["runs_total"],
                }
                if branch_delivery
                else None
            ),
        },
        "edit": {**edit, "description": info["description"]},
        "n_sims": n_sims,
        "seed": seed,
        "common_random_numbers": True,
        "chase_method": chase_method,
        "dp": dp_info,
        "conditions": conditions,
        "weather": (
            {
                "available": True,
                "source": "actual-match-weather",
                "attribution": "Weather data by Open-Meteo.com (CC BY 4.0)",
            }
            if setup.context.weather
            else {"available": False, "source": "median"}
        )
        if store.match_format == "ODI"
        else None,
        "unedited": unedited_summary,
        "edited": edited_summary,
        "delta": delta,
        "actual": actual,
        "assumptions": [
            "Model counterfactual, not causal proof: the edit changes the "
            "state and the model simulates from there; real captains would "
            "adapt in ways the model does not know.",
            "Bowling allocation follows the actual match (oracle plan) for "
            "overs that were bowled, filled by policy rotation afterwards, "
            "unless the edit changes an over.",
            "Batting order follows the actual appearance order plus squad "
            "remainder, unless the edit swaps not-yet-batted positions.",
            "Player form/skill snapshots are point-in-time as of the match "
            "date (prior matches only); 2026 is excluded from the history.",
            (
                "ODI morning weather is the actual match-day weather, held "
                "fixed across both branches."
                if setup.context.weather
                else "ODI weather unavailable for this match/bundle; typical "
                "(median) conditions are used in both branches."
            )
            if store.match_format == "ODI"
            else "Weather features are not used for this format.",
            "Early branch points produce wide distributions — that width "
            "is the honest answer, not a defect.",
        ],
    }


# ---------------------------------------------------------------------------
# Rule-based natural-language parser (no external LLM)
# ---------------------------------------------------------------------------

NL_EXAMPLES = [
    "what if Kohli got out on 20",
    "what if that six was a dot",
    "what if the dot ball was a four",
    "what if the target was 180",
    "what if Bumrah bowled the 18th over",
    "swap Dhoni and Jadeja in the batting order",
]


def _match_players(store: HistoryStore, order: int) -> list[str]:
    match = store.matches[order]
    ids: list[str] = []
    for idx in match["team1_players"] + match["team2_players"]:
        if 0 <= idx < len(store.players) and store.players[idx] not in ids:
            ids.append(store.players[idx])
    return ids


def _find_player(store: HistoryStore, order: int, text: str) -> tuple[str | None, str | None]:
    """Find a unique player named in ``text`` (full name or surname)."""
    lowered = f" {text.lower()} "
    candidates = _match_players(store, order)
    full = [
        pid
        for pid in candidates
        if f" {store.player_name(pid).lower()} " in lowered
        or store.player_name(pid).lower() in lowered
    ]
    if len(full) == 1:
        return full[0], None
    if len(full) > 1:
        names = ", ".join(store.player_name(pid) for pid in full)
        return None, f"That name matches more than one player ({names}); use the full name."
    surname_hits: dict[str, list[str]] = {}
    for pid in candidates:
        surname = store.player_name(pid).split()[-1].lower()
        if re.search(rf"\b{re.escape(surname)}\b", lowered):
            surname_hits.setdefault(surname, []).append(pid)
    hits = [pid for group in surname_hits.values() for pid in group]
    if len(hits) == 1:
        return hits[0], None
    if len(hits) > 1:
        names = ", ".join(store.player_name(pid) for pid in hits)
        return None, f"That surname matches more than one player ({names}); use the full name."
    return None, None


def parse_whatif_text(
    store: HistoryStore,
    *,
    match_id: str,
    innings_number: int,
    branch_index: int,
    text: str,
) -> dict[str, Any]:
    """Parse common phrasings into a structured edit for confirmation.

    Never guesses silently: returns ``{"parsed": False, "message": ...,
    "examples": [...]}`` when no rule matches or a name is ambiguous.
    """
    order = store.by_id.get(match_id)
    if order is None:
        raise ValueError(f"Unknown match_id {match_id!r}")
    cleaned = " ".join(text.strip().lower().split())
    cleaned = re.sub(r"^(what if|what-if|suppose|imagine)\s+", "", cleaned)

    def unparsed(message: str) -> dict[str, Any]:
        return {"parsed": False, "message": message, "examples": NL_EXAMPLES}

    target_match = re.search(r"target\s+(?:was|is|of|were)?\s*(\d{2,3})\b", cleaned)
    if target_match:
        if innings_number != 2:
            return unparsed("A target only exists in the chase — switch to innings 2.")
        target = int(target_match.group(1))
        return {
            "parsed": True,
            "edit": {"type": "change_target", "target_runs": target},
            "description": f"Change the target to {target}",
            "innings": innings_number,
            "branch_index": branch_index,
        }

    flip = re.search(
        r"(?:that\s+|the\s+)?(six|four|boundary|dot(?:\s+ball)?)\s+"
        r"(?:was|were|had been|became|is)\s+(?:a\s+)?(six|four|boundary|dot(?:\s+ball)?)",
        cleaned,
    )
    if flip:
        source, dest = flip.group(1), flip.group(2)
        source_runs = {"six": 6, "four": 4, "boundary": 4}.get(source, 0)
        dest_runs = {"six": 6, "four": 4, "boundary": 4}.get(dest, 0)
        if source_runs == dest_runs:
            return unparsed("That edit does not change the delivery outcome.")
        return {
            "parsed": True,
            "edit": {
                "type": "flip_outcome",
                "to_runs": dest_runs,
                "expected_from": source_runs,
            },
            "description": (
                f"The branch delivery ({source}) becomes a {dest}; "
                "pick the exact delivery with the branch picker first"
            ),
            "innings": innings_number,
            "branch_index": branch_index,
        }

    bowler_over = re.search(
        r"(.+?)\s+bowled\s+(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\s+over", cleaned
    )
    if bowler_over:
        player_id, problem = _find_player(store, order, bowler_over.group(1))
        if problem:
            return unparsed(problem)
        if player_id is None:
            return unparsed("I could not find that bowler in this match's squads.")
        over = int(bowler_over.group(2))
        return {
            "parsed": True,
            "edit": {"type": "change_bowler_over", "over": over, "bowler_id": player_id},
            "description": f"{store.player_name(player_id)} bowls over {over}",
            "innings": innings_number,
            "branch_index": branch_index,
        }

    swap = re.search(r"swap\s+(.+?)\s+and\s+(.+?)(?:\s+in\s+the\s+batting\s+order)?$", cleaned)
    if swap:
        first, problem_a = _find_player(store, order, swap.group(1))
        second, problem_b = _find_player(store, order, swap.group(2))
        if problem_a or problem_b:
            return unparsed(problem_a or problem_b or "Ambiguous player name.")
        if first is None or second is None:
            return unparsed("I could not find both players in this match's squads.")
        return {
            "parsed": True,
            "edit": {
                "type": "swap_batting_order",
                "player_id": first,
                "other_player_id": second,
            },
            "description": (
                f"Swap {store.player_name(first)} and {store.player_name(second)} "
                "in the batting order (both must not have batted yet at the branch)"
            ),
            "innings": innings_number,
            "branch_index": branch_index,
        }

    dismissed_score = re.search(
        r"(.+?)\s+(?:got out|was out|was dismissed|got dismissed|fell|departed)\s+"
        r"(?:on|at|for)\s+(\d{1,3})\b",
        cleaned,
    )
    if dismissed_score:
        player_id, problem = _find_player(store, order, dismissed_score.group(1))
        if problem:
            return unparsed(problem)
        if player_id is None:
            return unparsed(
                "I could not find that batter in this match's squads; "
                "try the full name as it appears in the scorecard."
            )
        score = int(dismissed_score.group(2))
        return {
            "parsed": True,
            "edit": {
                "type": "dismiss_batter_at_score",
                "player_id": player_id,
                "score": score,
            },
            "description": (
                f"{store.player_name(player_id)} is dismissed on {score} "
                "(branch moves to the delivery where they reached that score)"
            ),
            "innings": innings_number,
            "branch_index": branch_index,
        }

    dismissed_branch = re.search(
        r"(.+?)\s+(?:got out|was out|was dismissed|got dismissed|fell)\b", cleaned
    )
    if dismissed_branch:
        player_id, problem = _find_player(store, order, dismissed_branch.group(1))
        if problem:
            return unparsed(problem)
        if player_id is None:
            return unparsed(
                "I could not find that batter in this match's squads; "
                "try the full name as it appears in the scorecard."
            )
        return {
            "parsed": True,
            "edit": {"type": "dismiss_batter", "player_id": player_id},
            "description": (
                f"{store.player_name(player_id)} is dismissed at the branch point "
                "(they must be at the crease there)"
            ),
            "innings": innings_number,
            "branch_index": branch_index,
        }

    return unparsed(
        "I could not parse that into a supported edit. Try one of the "
        "examples, or use the structured controls — nothing was guessed."
    )
