"""Serving-bundle builder (Milestone 7).

The bundle is everything the web app needs at runtime, produced once
from the existing pipeline artifacts and never committed to the
public repository (model weights and processed data stay local):

    <bundle>/
      manifest.json            versions, file sizes + SHA-256, row counts
      model/full_seed*.pt      Milestone 4 ensemble checkpoints
      model/metrics.json       Milestone 4 metrics (temperatures, vocab sizes)
      model/encoder.json       fitted feature encoder (no refit at startup)
      model/vocabs.json        entity vocabularies
      state/snapshots.npz      prior-match snapshots as of end-2025 for
                               every player / matchup / venue-team combo
      state/snapshots_index.json
      state/event_table.npz    simulator detailed-event table (pre-2025)
      data/metadata.json       teams/players/venues/seasons for pickers

Serialising the fitted state (instead of shipping Parquet and
replaying history at startup) keeps the bundle a few MB, startup at
seconds, and resident memory low enough for the shared 8 GB VPS.

The 2026 season is the sealed final test: every input is filtered to
exclude it before anything is derived, so a bundle cannot leak it
into serving.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from cricket_predictor.api.report_data import MODEL_VERSION

SEALED_FROM = date(2026, 1, 1)
SNAPSHOT_AS_OF = date(2026, 1, 1)
BUNDLE_FORMAT_VERSION = 2
UNKNOWN_KEY = "__unknown__"

REQUIRED_FILES = (
    "manifest.json",
    "model/metrics.json",
    "model/encoder.json",
    "model/vocabs.json",
    "state/snapshots.npz",
    "state/snapshots_index.json",
    "state/event_table.npz",
    "data/metadata.json",
)


class BundleError(RuntimeError):
    """The serving bundle is missing or incomplete."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _matrix(snapshots: list[dict[str, Any]], columns: list[str]) -> np.ndarray:
    matrix = np.full((len(snapshots), len(columns)), np.nan, dtype=np.float64)
    for i, snapshot in enumerate(snapshots):
        for j, column in enumerate(columns):
            value = snapshot.get(column)
            if value is not None:
                matrix[i, j] = float(value)
    return matrix


def _build_metadata(
    matches: pl.DataFrame,
    deliveries: pl.DataFrame,
    players: pl.DataFrame,
    venues: pl.DataFrame,
) -> dict[str, Any]:
    activity = (
        deliveries.group_by("striker_id")
        .agg(pl.len().alias("balls_faced"))
        .rename({"striker_id": "player_id"})
        .join(
            deliveries.filter(pl.col("is_legal_delivery"))
            .group_by("bowler_id")
            .agg(pl.len().alias("balls_bowled"))
            .rename({"bowler_id": "player_id"}),
            on="player_id",
            how="full",
            coalesce=True,
        )
        .fill_null(0)
    )
    player_rows = (
        players.join(activity, on="player_id", how="left")
        .fill_null(0)
        .sort(["last_seen_date", "balls_faced"], descending=True)
        .to_dicts()
    )
    teams: dict[str, dict[str, Any]] = {}
    for row in matches.sort("match_date").to_dicts():
        for side in ("team_1", "team_2"):
            teams[row[side]] = {
                "name": row[side],
                "last_season": row["season"],
                "squad": [
                    {"player_id": pid, "name": pname}
                    for pid, pname in zip(
                        row[f"{side}_player_ids"] or [],
                        row[f"{side}_player_names"] or [],
                        strict=False,
                    )
                ],
            }
    return {
        "model_version": MODEL_VERSION,
        "snapshot_as_of": "end of IPL 2025",
        "players": [
            {
                "player_id": row["player_id"],
                "name": row["display_name"],
                "balls_faced": int(row["balls_faced"]),
                "balls_bowled": int(row["balls_bowled"]),
                "last_seen": str(row["last_seen_date"]),
            }
            for row in player_rows
        ],
        "venues": [
            {"venue_id": row["venue_id"], "name": row["venue_name"], "city": row["city"]}
            for row in venues.sort("venue_name").to_dicts()
        ],
        "teams": sorted(teams.values(), key=lambda t: (t["last_season"], t["name"]), reverse=True),
        "seasons": sorted(set(matches["season"].to_list())),
        "default_sims": 2000,
        "max_sims": 5000,
    }


def build_bundle(
    data_dir: str | Path = "data/processed",
    artifact_dir: str | Path = "artifacts/milestone-4",
    output_dir: str | Path = "artifacts/serving-bundle",
) -> dict[str, Any]:
    """Build the serving bundle from pipeline artifacts; return a summary."""
    from cricket_predictor.models.neural import ENTITY_COLUMNS, build_vocab
    from cricket_predictor.models.train import (
        MODEL_FEATURE_COLUMNS,
        OneHotFeatureEncoder,
        split_train_validation,
    )
    from cricket_predictor.simulator.engine import EVENT_FIELDS, EventTable
    from cricket_predictor.simulator.snapshots import (
        BATTER_SNAPSHOT_COLUMNS,
        BOWLER_SNAPSHOT_COLUMNS,
        MATCHUP_SNAPSHOT_COLUMNS,
        VENUE_TEAM_SNAPSHOT_COLUMNS,
        snapshot_provider_as_of,
    )

    data = Path(data_dir)
    artifacts = Path(artifact_dir)
    output = Path(output_dir)
    for required in (
        "features.parquet",
        "matches.parquet",
        "deliveries.parquet",
        "players.parquet",
        "venues.parquet",
    ):
        if not (data / required).is_file():
            raise BundleError(
                f"{data / required} not found; run the data/feature pipeline first "
                "(see README: download-and-build-ipl, build-features)"
            )
    metrics_path = artifacts / "metrics.json"
    if not metrics_path.is_file():
        raise BundleError(f"{metrics_path} not found; run `cricket-predictor train-neural` first")
    metrics = json.loads(metrics_path.read_text())
    seeds = [run["seed"] for run in metrics["variants"]["full"]["final_runs"]]
    checkpoints = [artifacts / f"full_seed{seed}.pt" for seed in seeds]
    for checkpoint in checkpoints:
        if not checkpoint.is_file():
            raise BundleError(f"{checkpoint} not found; rerun `train-neural`")

    # Filter the sealed season out of every input before deriving state.
    features = (
        pl.scan_parquet(data / "features.parquet")
        .filter((pl.col("season_start_year") <= 2025) & (~pl.col("is_super_over")))
        .collect()
    )
    matches = pl.read_parquet(data / "matches.parquet").filter(pl.col("match_date") < SEALED_FROM)
    deliveries = pl.read_parquet(data / "deliveries.parquet").filter(
        pl.col("match_date") < SEALED_FROM
    )
    last_seen: dict[str, date] = {}
    for row in matches.to_dicts():
        for side in ("team_1_player_ids", "team_2_player_ids"):
            for player_id in row[side] or []:
                if row["match_date"] > last_seen.get(player_id, date.min):
                    last_seen[player_id] = row["match_date"]
    players = (
        pl.read_parquet(data / "players.parquet")
        .filter(pl.col("first_seen_date") < SEALED_FROM)
        .select("player_id", "display_name", "first_seen_date")
        .with_columns(
            pl.col("player_id")
            .replace_strict(last_seen, default=None, return_dtype=pl.Date)
            .alias("last_seen_date")
        )
        .filter(pl.col("last_seen_date").is_not_null())
    )
    venues = pl.read_parquet(data / "venues.parquet").select("venue_id", "venue_name", "city")

    if output.exists():
        shutil.rmtree(output)
    for sub in ("model", "state", "data"):
        (output / sub).mkdir(parents=True)

    # Fitted encoder + vocabularies, refit on the exact pre-2025
    # training rows exactly as in training, then serialised.
    train, _validation = split_train_validation(features)
    encoder = OneHotFeatureEncoder(MODEL_FEATURE_COLUMNS).fit(train)
    if len(encoder.feature_names_) != metrics["tabular_dim"]:
        raise BundleError(
            "Refit encoder width does not match the neural artifact "
            f"({len(encoder.feature_names_)} != {metrics['tabular_dim']}); "
            "features.parquet may have changed since training"
        )
    vocabs = {column: build_vocab(train[column].to_list()) for column, _ in ENTITY_COLUMNS}
    if {c: len(v) for c, v in vocabs.items()} != metrics["vocab_sizes"]:
        raise BundleError("Refit vocabularies do not match the neural artifact")
    (output / "model" / "encoder.json").write_text(
        json.dumps(
            {
                "columns": encoder.columns,
                "numeric_columns": encoder.numeric_columns,
                "categorical_columns": encoder.categorical_columns,
                "medians": encoder.medians_,
                "means": encoder.means_,
                "stds": encoder.stds_,
                "categories": encoder.categories_,
                "feature_names": encoder.feature_names_,
            },
            sort_keys=True,
        )
    )
    (output / "model" / "vocabs.json").write_text(json.dumps(vocabs, sort_keys=True))
    for checkpoint in checkpoints:
        shutil.copyfile(checkpoint, output / "model" / checkpoint.name)
    shutil.copyfile(metrics_path, output / "model" / "metrics.json")

    # Prior-match snapshots as of the end of 2025.
    provider = snapshot_provider_as_of(matches, deliveries, SNAPSHOT_AS_OF)
    player_ids = players["player_id"].to_list()
    team_names = sorted(set(matches["team_1"].to_list()) | set(matches["team_2"].to_list()))
    venue_ids = venues["venue_id"].to_list()

    batter_keys = [UNKNOWN_KEY, *player_ids]
    bowler_keys = [UNKNOWN_KEY, *player_ids]
    batter_snaps = [
        provider.bundle_for([key], [], None, UNKNOWN_KEY, UNKNOWN_KEY).batter[key]
        for key in batter_keys
    ]
    bowler_snaps = [
        provider.bundle_for([], [key], None, UNKNOWN_KEY, UNKNOWN_KEY).bowler[key]
        for key in bowler_keys
    ]
    matchup_pairs = sorted(
        pair for pair, agg in provider._prior.matchup.items() if agg["balls"] > 0
    )
    matchup_snaps = [
        provider.bundle_for([b], [w], None, UNKNOWN_KEY, UNKNOWN_KEY).matchup[(b, w)]
        for b, w in matchup_pairs
    ]
    default_matchup = provider.bundle_for(
        [UNKNOWN_KEY], [UNKNOWN_KEY], None, UNKNOWN_KEY, UNKNOWN_KEY
    ).matchup[(UNKNOWN_KEY, UNKNOWN_KEY)]
    venue_team_keys = [
        (venue_id, batting, bowling)
        for venue_id in [UNKNOWN_KEY, *venue_ids]
        for batting in [UNKNOWN_KEY, *team_names]
        for bowling in [UNKNOWN_KEY, *team_names]
    ]
    venue_team_snaps = [
        provider.bundle_for(
            [],
            [],
            None if venue_id == UNKNOWN_KEY else venue_id,
            batting,
            bowling,
        ).venue_team
        for venue_id, batting, bowling in venue_team_keys
    ]
    np.savez_compressed(
        output / "state" / "snapshots.npz",
        batter=_matrix(batter_snaps, BATTER_SNAPSHOT_COLUMNS),
        bowler=_matrix(bowler_snaps, BOWLER_SNAPSHOT_COLUMNS),
        matchup=_matrix([default_matchup, *matchup_snaps], MATCHUP_SNAPSHOT_COLUMNS),
        venue_team=_matrix(venue_team_snaps, VENUE_TEAM_SNAPSHOT_COLUMNS),
    )
    (output / "state" / "snapshots_index.json").write_text(
        json.dumps(
            {
                "batter_columns": BATTER_SNAPSHOT_COLUMNS,
                "bowler_columns": BOWLER_SNAPSHOT_COLUMNS,
                "matchup_columns": MATCHUP_SNAPSHOT_COLUMNS,
                "venue_team_columns": VENUE_TEAM_SNAPSHOT_COLUMNS,
                "batter_keys": batter_keys,
                "bowler_keys": bowler_keys,
                "matchup_keys": [[b, w] for b, w in matchup_pairs],
                "venue_team_keys": [list(key) for key in venue_team_keys],
                "unknown_key": UNKNOWN_KEY,
            },
            sort_keys=True,
        )
    )

    event_table = EventTable.from_deliveries(deliveries)
    np.savez_compressed(
        output / "state" / "event_table.npz",
        **{
            f"{class_index}:{field}": event_table._events[class_index][field]
            for class_index in event_table._events
            for field in EVENT_FIELDS
        },
    )

    metadata = _build_metadata(matches, deliveries, players, venues)
    (output / "data" / "metadata.json").write_text(json.dumps(metadata, sort_keys=True))

    files = {}
    for path in sorted(output.rglob("*")):
        if path.is_file():
            files[str(path.relative_to(output))] = {
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
    manifest = {
        "bundle_format_version": BUNDLE_FORMAT_VERSION,
        "model_version": MODEL_VERSION,
        "built_at": datetime.now(UTC).isoformat(),
        "snapshot_as_of": "2026-01-01 (all data through the 2025 season)",
        "sealed_season_excluded": 2026,
        "rows": {
            "features": features.height,
            "matches": matches.height,
            "deliveries": deliveries.height,
            "players": players.height,
            "venues": venues.height,
            "matchup_pairs": len(matchup_pairs),
        },
        "files": files,
        "total_bytes": sum(entry["bytes"] for entry in files.values()),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return {
        "output_dir": str(output),
        "model_version": MODEL_VERSION,
        "rows": manifest["rows"],
        "total_bytes": manifest["total_bytes"],
        "files": sorted(files),
    }


def check_bundle(bundle_dir: str | Path) -> dict[str, Any]:
    """Validate a bundle directory and return its manifest."""
    bundle = Path(bundle_dir)
    missing = [name for name in REQUIRED_FILES if not (bundle / name).is_file()]
    if missing:
        raise BundleError(
            f"Serving bundle at {bundle} is missing {missing}. Build it with "
            "`cricket-predictor build-bundle` (see DEPLOYMENT.md) and point "
            "CRICKET_BUNDLE_DIR at the result."
        )
    manifest = json.loads((bundle / "manifest.json").read_text())
    if not sorted((bundle / "model").glob("full_seed*.pt")):
        raise BundleError(
            f"Serving bundle at {bundle} has no model checkpoints under model/; "
            "rebuild it with `cricket-predictor build-bundle`."
        )
    return manifest
