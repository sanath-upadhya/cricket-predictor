"""Serving-bundle builder (Milestones 7-8, 11-13).

Bundle format v6 (Milestone 13) is v5 plus the men's Test/first-class
route: ``models/test_pooled/`` (+ ``models/test_only/`` only if the
Test gate failed), ``state/test_pooled/`` snapshots,
``state/event_table_test.npz``, and multi-day simulator calibration
(``state/test_time_budget.npz`` lost-balls samples +
``state/test_follow_on.json`` enforcement rates, both fitted pre-2025).
What-if history for Test matches is deferred (documented in the
milestone report); ``whatif_formats`` stays ["ODI", "T20"]. The loader
accepts v2-v6.

Bundle format v5 (Milestone 12) is v4 plus the men's ODI/List A route:
``models/odi_pooled/`` (+ ``models/odi_only/`` only if the ODI gate
failed and the dual-within-format design ships), ``state/odi_pooled/``
snapshots, ``state/event_table_odi.npz`` and what-if history for ODI
matches (``data/history_odi.{npz,index.json}``). Metadata competitions
carry a ``format`` field. The loader accepts v2-v5, so the new image
deploys before the v5 bundle is swapped in (image first, bundle second)
and rollback is restoring the previous bundle directory.

Bundle format v3 (Milestone 8, pooled men's T20):

    <bundle>/
      manifest.json
      models/pooled/{encoder,vocabs,metrics}.json + full_seed*.pt
      models/ipl/...            only in the dual-bundle design (IPL gate
                                failed): copied from the previous bundle
      state/pooled/snapshots.{npz,index.json}   end-2025 prior snapshots,
                                venue/team split per competition context
      state/ipl/snapshots.*     dual only, copied from previous bundle
      state/event_table.npz
      data/metadata.json        competitions/teams/squads/players/venues

The loader also accepts format v2 (IPL-only) bundles, so the new image
can deploy before the new bundle is swapped in, and rolling back is
just restoring the previous bundle directory.

Legacy v2 layout (Milestone 7):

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
BUNDLE_FORMAT_VERSION = 7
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


def _reference_metadata() -> dict[str, Any]:
    """Milestone 14 reference tables for bundle metadata (v7+).

    Venue physics (Open-Meteo Elevation / Copernicus DEM, CC BY) and
    player attributes (Wikidata CC0 via Cricsheet register ID join).
    Old bundles lack these keys; serving treats them as unknown.
    """
    from cricket_predictor.features.reference import (
        load_player_attributes,
        load_venue_physics,
    )

    return {
        "venue_physics": load_venue_physics(),
        "player_attributes": load_player_attributes(),
        "reference_attribution": (
            "Venue altitude: Open-Meteo Elevation API / Copernicus DEM "
            "GLO-90 (CC BY 4.0). Player attributes: Wikidata (CC0) "
            "joined via Cricsheet Register (ODC-BY) identifiers."
        ),
    }


class BundleError(RuntimeError):
    """The serving bundle is missing or incomplete."""


def _release_memory() -> None:
    """Return freed arenas to the OS between format sections.

    The v6 build loads each format's deliveries in turn (Test alone is
    5.2M rows); without this, retained T20+ODI tables plus allocator
    arenas OOM a 6GB build VM even though each format fits alone.
    """

    import gc

    gc.collect()
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:  # noqa: BLE001 - best-effort on non-glibc
        pass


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
        .with_columns(pl.col("player_id").cast(pl.String))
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
                "last_seen": str(row["match_date"]),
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
        "teams": sorted(
            teams.values(),
            key=lambda t: (t.get("last_seen", t["last_season"]), t["name"]),
            reverse=True,
        ),
        "seasons": sorted(set(matches["season"].to_list())),
        "default_sims": 2000,
        "max_sims": 5000,
    }


def _build_legacy_bundle(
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
    deliveries = _load_bundle_deliveries(data)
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
    # Venues filtered to pre-2026 matches: a venue first seen in the
    # sealed season must not appear in metadata.
    venues = (
        pl.read_parquet(data / "venues.parquet")
        .select("venue_id", "venue_name", "city")
        .filter(pl.col("venue_id").is_in(matches["venue_id"].unique().to_list()))
    )

    # Refuse path overlaps before deleting anything: output must not be
    # (or contain / be contained by) the data, artifact or previous
    # bundle directories.
    resolved_output = output.resolve()
    for label, other in (
        ("data-dir", data),
        ("artifact-dir", artifacts),
    ):
        if other is None:
            continue
        resolved_other = other.resolve()
        if (
            resolved_output == resolved_other
            or resolved_output.is_relative_to(resolved_other)
            or resolved_other.is_relative_to(resolved_output)
        ):
            raise BundleError(
                f"build-bundle output {output} overlaps {label} {other}; "
                "choose a separate output directory."
            )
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
    metadata.update(_reference_metadata())
    (output / "data" / "metadata.json").write_text(json.dumps(metadata, sort_keys=True))

    files = {}
    for path in sorted(output.rglob("*")):
        if path.is_file():
            files[str(path.relative_to(output))] = {
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
    manifest = {
        "bundle_format_version": 2,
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


def _checkpoint_seeds(model_dir: Path) -> list[int]:
    seeds = []
    for path in model_dir.glob("full_seed*.pt"):
        stem = path.stem.removeprefix("full_seed")
        if stem.isdigit():
            seeds.append(int(stem))
    return sorted(seeds)


def _validate_ensemble_seeds(bundle: Path, manifest: dict[str, Any], version: int) -> None:
    """Exact seed-set validation (Milestone 14 bundle v7).

    Manifest ``ensemble_seeds`` must name every route present, and for
    each route the checkpoint files and metrics ``final_runs`` must
    match that seed list exactly (no stray/missing seeds). Required
    for v7; validated when present on older bundles.
    """
    routes = ["pooled"]
    if manifest.get("dual_bundle"):
        routes.append("ipl")
    if version in (5, 6, 7):
        routes.append("odi_pooled")
        if manifest.get("odi_dual_bundle"):
            routes.append("odi_only")
    if version in (6, 7):
        routes.append("test_pooled")
        if manifest.get("test_dual_bundle"):
            routes.append("test_only")
    ensemble_seeds = manifest.get("ensemble_seeds")
    if ensemble_seeds is None:
        if version == 7:
            raise BundleError(
                f"Serving bundle at {bundle} manifest lacks ensemble_seeds "
                "(required for bundle v7); rebuild it."
            )
        return
    if not isinstance(ensemble_seeds, dict) or set(ensemble_seeds) != set(routes):
        raise BundleError(
            f"Serving bundle at {bundle} ensemble_seeds routes "
            f"{sorted(ensemble_seeds) if isinstance(ensemble_seeds, dict) else ensemble_seeds!r} "
            f"do not match bundle routes {sorted(routes)}; rebuild it."
        )
    for route in routes:
        declared = ensemble_seeds[route]
        if (
            not isinstance(declared, list)
            or not declared
            or len(set(declared)) != len(declared)
            or not all(isinstance(seed, int) for seed in declared)
        ):
            raise BundleError(
                f"Serving bundle at {bundle} ensemble_seeds[{route!r}] is not a "
                f"non-empty unique seed list: {declared!r}."
            )
        checkpoints = _checkpoint_seeds(bundle / "models" / route)
        if checkpoints != sorted(declared):
            raise BundleError(
                f"Serving bundle at {bundle} route {route} checkpoints {checkpoints} "
                f"do not match manifest ensemble_seeds {sorted(declared)}; rebuild it."
            )
        metrics = json.loads((bundle / "models" / route / "metrics.json").read_text())
        final_runs = (
            metrics.get("final_runs")
            or ((metrics.get("variants") or {}).get("full") or {}).get("final_runs")
            or []
        )
        metric_seeds = sorted(run.get("seed") for run in final_runs)
        if metric_seeds != sorted(declared):
            raise BundleError(
                f"Serving bundle at {bundle} route {route} metrics final_runs seeds "
                f"{metric_seeds} do not match manifest ensemble_seeds "
                f"{sorted(declared)}; rebuild it."
            )


def check_bundle(bundle_dir: str | Path) -> dict[str, Any]:
    """Validate a bundle directory (format v2-v7) and return its manifest."""
    bundle = Path(bundle_dir)
    manifest_path = bundle / "manifest.json"
    if not manifest_path.is_file():
        raise BundleError(
            f"Serving bundle at {bundle} is missing ['manifest.json']. Build it with "
            "`cricket-predictor build-bundle` (see DEPLOYMENT.md) and point "
            "CRICKET_BUNDLE_DIR at the result."
        )
    manifest = json.loads(manifest_path.read_text())
    version = manifest.get("bundle_format_version", 2)
    if version not in (2, 3, 4, 5, 6, 7):
        raise BundleError(
            f"Serving bundle at {bundle} has unsupported bundle_format_version "
            f"{version!r} (this image reads v2-v7); deploy a newer image "
            "or restore the previous bundle."
        )
    if version in (3, 4, 5, 6, 7):
        # Manifest is authoritative: a dual bundle must carry the IPL
        # route, and a non-dual bundle must not carry a stray one. Silent
        # fallback would defeat the IPL non-inferiority gate.
        dual = manifest.get("dual_bundle")
        if not isinstance(dual, bool):
            raise BundleError(
                f"Serving bundle at {bundle} manifest lacks a boolean dual_bundle flag."
            )
        required = [
            "models/pooled/encoder.json",
            "models/pooled/vocabs.json",
            "models/pooled/metrics.json",
            "state/pooled/snapshots.npz",
            "state/pooled/snapshots_index.json",
            "state/event_table.npz",
            "data/metadata.json",
        ]
        if version in (4, 5, 6, 7):
            # v4 adds the what-if historical match index (pre-2026 only).
            required += ["data/history.npz", "data/history_index.json"]
        if version in (5, 6, 7):
            required += [
                "models/odi_pooled/encoder.json",
                "models/odi_pooled/vocabs.json",
                "models/odi_pooled/metrics.json",
                "state/odi_pooled/snapshots.npz",
                "state/odi_pooled/snapshots_index.json",
                "state/event_table_odi.npz",
                "data/history_odi.npz",
                "data/history_odi_index.json",
            ]
            odi_dual = manifest.get("odi_dual_bundle")
            if not isinstance(odi_dual, bool):
                raise BundleError(
                    f"Serving bundle at {bundle} manifest lacks a boolean odi_dual_bundle flag."
                )
            if odi_dual:
                required += [
                    "models/odi_only/encoder.json",
                    "models/odi_only/vocabs.json",
                    "models/odi_only/metrics.json",
                    "state/odi_only/snapshots.npz",
                    "state/odi_only/snapshots_index.json",
                ]
            elif (bundle / "models" / "odi_only").exists() or (
                bundle / "state" / "odi_only"
            ).exists():
                raise BundleError(
                    f"Serving bundle at {bundle} is non-dual for ODI in its "
                    "manifest but carries an odi_only route; rebuild it."
                )
        if version in (6, 7):
            required += [
                "models/test_pooled/encoder.json",
                "models/test_pooled/vocabs.json",
                "models/test_pooled/metrics.json",
                "state/test_pooled/snapshots.npz",
                "state/test_pooled/snapshots_index.json",
                "state/event_table_test.npz",
                "state/test_time_budget.npz",
                "state/test_follow_on.json",
            ]
            policy_path = bundle / "state" / "test_draw_policy.json"
            if policy_path.is_file():
                # Optional M14 tables: must parse as a DrawPolicy, but
                # old bundles without the file still load (M13 policy).
                from cricket_predictor.simulator.test_match import load_draw_policy

                if load_draw_policy(bundle) is None:
                    raise BundleError(f"Serving bundle at {bundle} has an unreadable draw policy.")
            test_dual = manifest.get("test_dual_bundle")
            if not isinstance(test_dual, bool):
                raise BundleError(
                    f"Serving bundle at {bundle} manifest lacks a boolean test_dual_bundle flag."
                )
            if test_dual:
                required += [
                    "models/test_only/encoder.json",
                    "models/test_only/vocabs.json",
                    "models/test_only/metrics.json",
                    "state/test_only/snapshots.npz",
                    "state/test_only/snapshots_index.json",
                ]
            elif (bundle / "models" / "test_only").exists() or (
                bundle / "state" / "test_only"
            ).exists():
                raise BundleError(
                    f"Serving bundle at {bundle} is non-dual for Test in its "
                    "manifest but carries a test_only route; rebuild it."
                )
        if dual:
            required += [
                "models/ipl/encoder.json",
                "models/ipl/vocabs.json",
                "models/ipl/metrics.json",
                "state/ipl/snapshots.npz",
                "state/ipl/snapshots_index.json",
            ]
        elif (bundle / "models" / "ipl").exists() or (bundle / "state" / "ipl").exists():
            raise BundleError(
                f"Serving bundle at {bundle} is non-dual in its manifest but "
                "carries an IPL route; rebuild it."
            )
        missing = [name for name in required if not (bundle / name).is_file()]
        if missing:
            raise BundleError(f"Serving bundle at {bundle} is missing {missing}.")
        if not sorted((bundle / "models" / "pooled").glob("full_seed*.pt")):
            raise BundleError(f"Serving bundle at {bundle} has no pooled checkpoints; rebuild it.")
        if dual and not sorted((bundle / "models" / "ipl").glob("full_seed*.pt")):
            raise BundleError(f"Serving bundle at {bundle} has no IPL checkpoints; rebuild it.")
        if version in (5, 6, 7):
            if not sorted((bundle / "models" / "odi_pooled").glob("full_seed*.pt")):
                raise BundleError(f"Serving bundle at {bundle} has no ODI checkpoints; rebuild it.")
            if manifest.get("odi_dual_bundle") and not sorted(
                (bundle / "models" / "odi_only").glob("full_seed*.pt")
            ):
                raise BundleError(
                    f"Serving bundle at {bundle} has no odi_only checkpoints; rebuild it."
                )
        if version in (6, 7):
            if not sorted((bundle / "models" / "test_pooled").glob("full_seed*.pt")):
                raise BundleError(
                    f"Serving bundle at {bundle} has no Test checkpoints; rebuild it."
                )
            if manifest.get("test_dual_bundle") and not sorted(
                (bundle / "models" / "test_only").glob("full_seed*.pt")
            ):
                raise BundleError(
                    f"Serving bundle at {bundle} has no test_only checkpoints; rebuild it."
                )
        _validate_ensemble_seeds(bundle, manifest, version)
        if version == 7:
            if not isinstance(manifest.get("odi_weather_enabled"), bool):
                raise BundleError(
                    f"Serving bundle at {bundle} manifest lacks a boolean "
                    "odi_weather_enabled flag (required for bundle v7)."
                )
            if not manifest.get("weather_source"):
                raise BundleError(
                    f"Serving bundle at {bundle} manifest lacks weather_source "
                    "attribution (required for bundle v7)."
                )
        if manifest.get("odi_weather_enabled"):
            if not (bundle / "data" / "venues_odi.json").is_file():
                raise BundleError(
                    f"Serving bundle at {bundle} enables ODI weather but lacks "
                    "data/venues_odi.json; rebuild it."
                )
            from cricket_predictor.enrichment.weather import ODI_WEATHER_FEATURE_COLUMNS

            encoder = json.loads((bundle / "models" / "odi_pooled" / "encoder.json").read_text())
            missing_weather = [
                c for c in ODI_WEATHER_FEATURE_COLUMNS if c not in encoder.get("columns", [])
            ]
            if missing_weather:
                raise BundleError(
                    f"Serving bundle at {bundle} enables ODI weather but the ODI "
                    f"encoder lacks weather columns {missing_weather}; rebuild it."
                )
        elif manifest.get("odi_weather_enabled") is False and version in (5, 6, 7):
            from cricket_predictor.enrichment.weather import ODI_WEATHER_FEATURE_COLUMNS

            encoder_path = bundle / "models" / "odi_pooled" / "encoder.json"
            if encoder_path.is_file():
                encoder = json.loads(encoder_path.read_text())
                if any(c in encoder.get("columns", []) for c in ODI_WEATHER_FEATURE_COLUMNS):
                    raise BundleError(
                        f"Serving bundle at {bundle} ODI encoder carries weather "
                        "columns but manifest odi_weather_enabled is false; rebuild it."
                    )
        return manifest
    if (bundle / "models" / "pooled").exists():
        raise BundleError(
            f"Serving bundle at {bundle} has a v2 manifest but carries a pooled route; rebuild it."
        )
    missing = [name for name in REQUIRED_FILES if not (bundle / name).is_file()]
    if missing:
        raise BundleError(
            f"Serving bundle at {bundle} is missing {missing}. Build it with "
            "`cricket-predictor build-bundle` (see DEPLOYMENT.md) and point "
            "CRICKET_BUNDLE_DIR at the result."
        )
    if not sorted((bundle / "model").glob("full_seed*.pt")):
        raise BundleError(
            f"Serving bundle at {bundle} has no model checkpoints under model/; "
            "rebuild it with `cricket-predictor build-bundle`."
        )
    return manifest


def _build_pooled_metadata(
    matches: pl.DataFrame,
    deliveries: pl.DataFrame,
    players: pl.DataFrame,
    venues: pl.DataFrame,
    model_version: str,
    registry: Any = None,
    snapshot_label: str = "end of 2025 (all men's T20)",
) -> dict[str, Any]:
    from cricket_predictor.competitions import COMPETITIONS

    if registry is None:
        registry = COMPETITIONS
    base = _build_metadata(matches, deliveries, players, venues)
    venue_by_id = {row["venue_id"]: row for row in venues.to_dicts()}
    competitions = []
    for competition in registry:
        comp_matches = matches.filter(pl.col("competition_id") == competition.competition_id)
        if comp_matches.height == 0:
            continue
        teams: dict[str, dict[str, Any]] = {}
        venue_ids: set[str] = set()
        for row in comp_matches.sort("match_date").to_dicts():
            venue_ids.add(row["venue_id"])
            for side in ("team_1", "team_2"):
                teams[row[side]] = {
                    "name": row[side],
                    "last_season": row["season"],
                    "last_seen": str(row["match_date"]),
                    "squad": [
                        {"player_id": pid, "name": pname}
                        for pid, pname in zip(
                            row[f"{side}_player_ids"] or [],
                            row[f"{side}_player_names"] or [],
                            strict=False,
                        )
                    ],
                }
        competitions.append(
            {
                "competition_id": competition.competition_id,
                "name": competition.name,
                "format": competition.format,
                "matches": comp_matches.height,
                "teams": sorted(
                    teams.values(),
                    key=lambda t: (t.get("last_seen", t["last_season"]), t["name"]),
                    reverse=True,
                ),
                "venues": sorted(
                    (
                        {
                            "venue_id": venue_id,
                            "name": venue_by_id[venue_id]["venue_name"],
                            "city": venue_by_id[venue_id]["city"],
                        }
                        for venue_id in venue_ids
                        if venue_id in venue_by_id
                    ),
                    key=lambda v: v["name"],
                ),
            }
        )
    base.update(
        {
            "model_version": model_version,
            "snapshot_as_of": snapshot_label,
            "competitions": competitions,
        }
    )
    return base


def _write_pooled_snapshots(
    output: Path,
    matches: pl.DataFrame,
    deliveries: pl.DataFrame,
    player_ids: list[str],
    route: str = "pooled",
) -> dict[str, Any]:
    """End-2025 prior snapshots; venue/team split by competition context.

    Splitting venue and team priors into separate matrices avoids the
    venue x batting-team x bowling-team cartesian product, which explodes
    across 18 competitions.
    """

    from cricket_predictor.simulator.snapshots import (
        BATTER_SNAPSHOT_COLUMNS,
        BOWLER_SNAPSHOT_COLUMNS,
        MATCHUP_SNAPSHOT_COLUMNS,
        snapshot_provider_as_of,
    )

    venue_columns = [
        "venue_prior_matches",
        "venue_prior_runs_per_legal_ball",
        "venue_prior_wicket_rate_per_legal_ball",
        "venue_prior_first_innings_runs",
    ]
    batting_columns = [
        "batting_team_prior_matches",
        "batting_team_prior_runs_per_legal_ball",
        "batting_team_prior_wicket_rate_per_legal_ball",
    ]
    bowling_columns = [
        "bowling_team_prior_matches",
        "bowling_team_prior_runs_conceded_per_legal_ball",
        "bowling_team_prior_wicket_rate_per_legal_ball",
    ]
    provider = snapshot_provider_as_of(matches, deliveries, SNAPSHOT_AS_OF)
    prior = provider._prior  # noqa: SLF001 - same package, exact snapshots
    batter_keys = [UNKNOWN_KEY, *player_ids]
    bowler_keys = [UNKNOWN_KEY, *player_ids]
    batter_snaps = [prior.batter_snapshot(key, SNAPSHOT_AS_OF) for key in batter_keys]
    bowler_snaps = [prior.bowler_snapshot(key, SNAPSHOT_AS_OF) for key in bowler_keys]
    matchup_pairs = sorted(pair for pair, agg in prior.matchup.items() if agg["balls"] > 0)
    matchup_snaps = [prior.matchup_snapshot(b, w) for b, w in matchup_pairs]
    default_matchup = prior.matchup_snapshot(UNKNOWN_KEY, UNKNOWN_KEY)
    venue_keys = [[UNKNOWN_KEY, UNKNOWN_KEY]] + [
        [competition_id, venue_id] for competition_id, venue_id in sorted(prior.venue_matches)
    ]
    venue_snaps = [
        prior.venue_snapshot(None if venue_id == UNKNOWN_KEY else venue_id, competition_id)
        for competition_id, venue_id in venue_keys
    ]
    team_keys = [[UNKNOWN_KEY, UNKNOWN_KEY]] + [
        [competition_id, team] for competition_id, team in sorted(prior.team_matches)
    ]
    batting_snaps = [
        prior.team_snapshot(team, UNKNOWN_KEY, competition_id) for competition_id, team in team_keys
    ]
    bowling_snaps = [
        prior.team_snapshot(UNKNOWN_KEY, team, competition_id) for competition_id, team in team_keys
    ]
    state_dir = output / "state" / route
    state_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        state_dir / "snapshots.npz",
        batter=_matrix(batter_snaps, BATTER_SNAPSHOT_COLUMNS),
        bowler=_matrix(bowler_snaps, BOWLER_SNAPSHOT_COLUMNS),
        matchup=_matrix([default_matchup, *matchup_snaps], MATCHUP_SNAPSHOT_COLUMNS),
        venue=_matrix(venue_snaps, venue_columns),
        team_batting=_matrix(batting_snaps, batting_columns),
        team_bowling=_matrix(bowling_snaps, bowling_columns),
    )
    (state_dir / "snapshots_index.json").write_text(
        json.dumps(
            {
                "batter_columns": BATTER_SNAPSHOT_COLUMNS,
                "bowler_columns": BOWLER_SNAPSHOT_COLUMNS,
                "matchup_columns": MATCHUP_SNAPSHOT_COLUMNS,
                "venue_columns": venue_columns,
                "team_batting_columns": batting_columns,
                "team_bowling_columns": bowling_columns,
                "batter_keys": batter_keys,
                "bowler_keys": bowler_keys,
                "matchup_keys": [[b, w] for b, w in matchup_pairs],
                "venue_keys": venue_keys,
                "team_keys": team_keys,
                "unknown_key": UNKNOWN_KEY,
            },
            sort_keys=True,
        )
    )
    return {
        "matchup_pairs": len(matchup_pairs),
        "venue_contexts": len(venue_keys) - 1,
        "team_contexts": len(team_keys) - 1,
    }


# Delivery columns the bundle build actually reads (snapshots, event
# table, metadata activity, what-if history, Test time/follow-on fits).
# Loading only these, with IDs/teams as categoricals, keeps the v6
# build (5.2M Test deliveries) inside a 6GB VM; the full canonical
# frame with name/list columns OOMs alongside the other formats.
_BUNDLE_DELIVERY_COLUMNS = [
    "match_id",
    "competition_id",
    "match_date",
    "innings_index",
    "innings_team",
    "bowling_team",
    "is_super_over",
    "target_runs",
    "target_overs",
    "over_index",
    "delivery_index_in_innings",
    "delivery_index_in_over",
    "legal_balls_before_in_innings",
    "legal_balls_before_in_over",
    "score_before",
    "wickets_before",
    "striker_id",
    "non_striker_id",
    "bowler_id",
    "runs_batter",
    "runs_extras",
    "runs_total",
    "extras_wides",
    "extras_no_balls",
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
_BUNDLE_CATEGORICAL_COLUMNS = [
    "match_id",
    "competition_id",
    "innings_team",
    "bowling_team",
    "striker_id",
    "non_striker_id",
    "bowler_id",
]


def _load_bundle_deliveries(data: Path) -> pl.DataFrame:
    """Pre-2026 deliveries, slim columns + categorical IDs (memory)."""

    return (
        pl.scan_parquet(data / "deliveries.parquet")
        .filter(pl.col("match_date") < SEALED_FROM)
        .select(_BUNDLE_DELIVERY_COLUMNS)
        .with_columns([pl.col(name).cast(pl.Categorical) for name in _BUNDLE_CATEGORICAL_COLUMNS])
        .collect(engine="streaming")
    )


def _load_bundle_tables(
    data: Path,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Pre-2026 matches/deliveries/players/venues for one format's data dir."""

    matches = pl.read_parquet(data / "matches.parquet").filter(pl.col("match_date") < SEALED_FROM)
    deliveries = _load_bundle_deliveries(data)
    last_seen: dict[str, date] = {}
    for row in matches.select("match_date", "team_1_player_ids", "team_2_player_ids").to_dicts():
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
    venues = (
        pl.read_parquet(data / "venues.parquet")
        .select("venue_id", "venue_name", "city")
        .filter(pl.col("venue_id").is_in(matches["venue_id"].unique().to_list()))
    )
    return matches, deliveries, players, venues


def _copy_variant_model(
    artifacts: Path, metrics: dict[str, Any], variant: str, model_dir: Path
) -> list[int]:
    """Copy one trained variant's encoder/vocabs/checkpoints into the bundle."""

    variant_dir = artifacts / variant
    for required in ("encoder.json", "vocabs.json"):
        if not (variant_dir / required).is_file():
            raise BundleError(f"{variant_dir / required} not found; rerun training")
    seeds = [run["seed"] for run in metrics["variants"][variant]["final_runs"]]
    model_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(variant_dir / "encoder.json", model_dir / "encoder.json")
    shutil.copyfile(variant_dir / "vocabs.json", model_dir / "vocabs.json")
    for seed in seeds:
        checkpoint = variant_dir / f"full_seed{seed}.pt"
        if not checkpoint.is_file():
            raise BundleError(f"{checkpoint} not found; rerun training")
        shutil.copyfile(checkpoint, model_dir / checkpoint.name)
    variant_metrics = {
        "variant": variant,
        "tabular_dim": metrics["variants"][variant]["tabular_dim"],
        "vocab_sizes": metrics["variants"][variant]["vocab_sizes"],
        "config": metrics["config"],
        "final_runs": metrics["variants"][variant]["final_runs"],
    }
    (model_dir / "metrics.json").write_text(json.dumps(variant_metrics, indent=2, sort_keys=True))
    return [int(seed) for seed in seeds]


def _write_event_table(path: Path, deliveries: pl.DataFrame) -> None:
    from cricket_predictor.simulator.engine import EVENT_FIELDS, EventTable

    event_table = EventTable.from_deliveries(deliveries, max_match_date=date(2025, 1, 1))
    np.savez_compressed(
        path,
        **{
            f"{class_index}:{field}": event_table._events[class_index][field]
            for class_index in event_table._events
            for field in EVENT_FIELDS
        },
    )


def build_pooled_bundle(
    data_dir: str | Path = "data/processed-t20",
    artifact_dir: str | Path = "artifacts/milestone-8",
    output_dir: str | Path = "artifacts/serving-bundle",
    *,
    ipl_bundle_dir: str | Path | None = None,
    odi_data_dir: str | Path | None = None,
    odi_artifact_dir: str | Path | None = None,
    test_data_dir: str | Path | None = None,
    test_artifact_dir: str | Path | None = None,
    odi_venues_reference: str | Path = "data/reference/venues_odi.csv",
    odi_match_weather_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build bundle v4 (T20), v5 (+ODI/List A), v6/v7 (+Test/first-class).

    Milestone 14 (v7): manifest records ``ensemble_seeds`` per route,
    ``odi_weather_enabled`` and ``weather_source`` attribution; the ODI
    shipping variant comes from the ODI metrics (``pooled_weather``
    when the weather re-gate passed) and ``data/venues_odi.json`` plus
    per-match ODI weather in the what-if history ship with the bundle.

    Dual design: when the pooled model failed the IPL gate
    (``metrics.json`` shipping.dual_bundle), ``ipl_bundle_dir`` must point
    at the previous v2 bundle; its IPL model + snapshots are copied in and
    IPL requests route to it. With ``odi_data_dir``/``odi_artifact_dir``
    (Milestone 12 artifacts) the ODI/List A route is added and the bundle
    becomes format v5; if the ODI gate failed, the odi_only variant ships
    alongside for ODI internationals. 2026 is filtered from every input.
    """

    data, artifacts, output = Path(data_dir), Path(artifact_dir), Path(output_dir)
    metrics_path = artifacts / "metrics.json"
    if not metrics_path.is_file():
        raise BundleError(f"{metrics_path} not found; run `cricket-predictor train-pooled` first")
    metrics = json.loads(metrics_path.read_text())
    shipping = metrics.get("shipping", {})
    variant = shipping.get("variant", "all")
    dual = bool(shipping.get("dual_bundle"))
    if dual and ipl_bundle_dir is None:
        raise BundleError(
            "Pooled model failed the IPL gate (dual-bundle design): pass "
            "--ipl-bundle-dir pointing at the previous IPL-only bundle."
        )
    variant_dir = artifacts / variant
    for required in ("encoder.json", "vocabs.json"):
        if not (variant_dir / required).is_file():
            raise BundleError(f"{variant_dir / required} not found; rerun train-pooled")
    seeds = [run["seed"] for run in metrics["variants"][variant]["final_runs"]]
    checkpoints = [variant_dir / f"full_seed{seed}.pt" for seed in seeds]
    for checkpoint in checkpoints:
        if not checkpoint.is_file():
            raise BundleError(f"{checkpoint} not found; rerun train-pooled")

    matches = pl.read_parquet(data / "matches.parquet").filter(pl.col("match_date") < SEALED_FROM)
    deliveries = _load_bundle_deliveries(data)
    last_seen: dict[str, date] = {}
    for row in matches.select("match_date", "team_1_player_ids", "team_2_player_ids").to_dicts():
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
    # Venues filtered to pre-2026 matches: a venue first seen in the
    # sealed season must not appear in metadata.
    venues = (
        pl.read_parquet(data / "venues.parquet")
        .select("venue_id", "venue_name", "city")
        .filter(pl.col("venue_id").is_in(matches["venue_id"].unique().to_list()))
    )

    # Refuse path overlaps before deleting anything: output must not be
    # (or contain / be contained by) the data, artifact or previous
    # bundle directories.
    resolved_output = output.resolve()
    for label, other in (
        ("data-dir", data),
        ("artifact-dir", artifacts),
        ("ipl-bundle-dir", Path(ipl_bundle_dir) if ipl_bundle_dir else None),
        ("odi-data-dir", Path(odi_data_dir) if odi_data_dir else None),
        ("odi-artifact-dir", Path(odi_artifact_dir) if odi_artifact_dir else None),
        ("test-data-dir", Path(test_data_dir) if test_data_dir else None),
        ("test-artifact-dir", Path(test_artifact_dir) if test_artifact_dir else None),
    ):
        if other is None:
            continue
        resolved_other = other.resolve()
        if (
            resolved_output == resolved_other
            or resolved_output.is_relative_to(resolved_other)
            or resolved_other.is_relative_to(resolved_output)
        ):
            raise BundleError(
                f"build-bundle output {output} overlaps {label} {other}; "
                "choose a separate output directory."
            )
    if dual:
        previous_manifest = check_bundle(Path(ipl_bundle_dir))  # type: ignore[arg-type]
        if previous_manifest.get("bundle_format_version", 2) != 2:
            raise BundleError("--ipl-bundle-dir must point at the previous v2 IPL bundle.")
    if output.exists():
        shutil.rmtree(output)
    model_dir = output / "models" / "pooled"
    model_dir.mkdir(parents=True)
    (output / "state").mkdir(parents=True)
    (output / "data").mkdir(parents=True)
    shutil.copyfile(variant_dir / "encoder.json", model_dir / "encoder.json")
    shutil.copyfile(variant_dir / "vocabs.json", model_dir / "vocabs.json")
    for checkpoint in checkpoints:
        shutil.copyfile(checkpoint, model_dir / checkpoint.name)
    variant_metrics = {
        "variant": variant,
        "tabular_dim": metrics["variants"][variant]["tabular_dim"],
        "vocab_sizes": metrics["variants"][variant]["vocab_sizes"],
        "config": metrics["config"],
        "final_runs": metrics["variants"][variant]["final_runs"],
    }
    (model_dir / "metrics.json").write_text(json.dumps(variant_metrics, indent=2, sort_keys=True))
    ensemble_seeds: dict[str, list[int]] = {"pooled": [int(seed) for seed in seeds]}

    if dual:
        previous = Path(ipl_bundle_dir)  # type: ignore[arg-type]
        ipl_model = output / "models" / "ipl"
        ipl_model.mkdir(parents=True)
        for name in ("encoder.json", "vocabs.json", "metrics.json"):
            shutil.copyfile(previous / "model" / name, ipl_model / name)
        for checkpoint in sorted((previous / "model").glob("full_seed*.pt")):
            shutil.copyfile(checkpoint, ipl_model / checkpoint.name)
        ensemble_seeds["ipl"] = _checkpoint_seeds(ipl_model)
        ipl_state = output / "state" / "ipl"
        ipl_state.mkdir(parents=True)
        for name in ("snapshots.npz", "snapshots_index.json"):
            shutil.copyfile(previous / "state" / name, ipl_state / name)

    snapshot_rows = _write_pooled_snapshots(
        output, matches, deliveries, players["player_id"].to_list()
    )
    _write_event_table(output / "state" / "event_table.npz", deliveries)
    from cricket_predictor.whatif import write_history

    history_rows = write_history(output / "data", matches, deliveries, players, venues)
    model_version = "m8-pooled-t20-dual-v1" if dual else "m8-pooled-t20-v1"
    metadata = _build_pooled_metadata(matches, deliveries, players, venues, model_version)
    t20_rows = {
        "matches": matches.height,
        "deliveries": deliveries.height,
        "players": players.height,
        "venues": venues.height,
    }
    del matches, deliveries, players, venues
    _release_memory()
    bundle_version = 4
    odi_dual = False
    odi_weather_enabled = False
    odi_rows: dict[str, Any] = {}
    if odi_data_dir is not None and odi_artifact_dir is not None:
        from cricket_predictor.competitions import ODI_COMPETITIONS

        odi_artifacts = Path(odi_artifact_dir)
        odi_metrics_path = odi_artifacts / "metrics.json"
        if not odi_metrics_path.is_file():
            raise BundleError(
                f"{odi_metrics_path} not found; run `cricket-predictor train-odi` first"
            )
        odi_metrics = json.loads(odi_metrics_path.read_text())
        odi_shipping = odi_metrics.get("shipping", {})
        odi_dual = bool(odi_shipping.get("dual_bundle"))
        odi_variant = odi_shipping.get("variant", "pooled")
        odi_weather_enabled = bool(odi_shipping.get("weather_enabled"))
        if odi_variant == "pooled_weather" and not odi_weather_enabled:
            raise BundleError(
                "ODI shipping variant is pooled_weather but weather_enabled is "
                "false (re-gate failed); refusing to ship weather. Retrain or "
                "ship the pooled variant."
            )
        if odi_weather_enabled and odi_variant != "pooled_weather":
            raise BundleError(
                f"ODI weather_enabled but shipping variant is {odi_variant!r}, "
                "not pooled_weather; inconsistent metrics, rebuild training."
            )
        o_matches, o_deliveries, o_players, o_venues = _load_bundle_tables(Path(odi_data_dir))
        ensemble_seeds["odi_pooled"] = _copy_variant_model(
            odi_artifacts, odi_metrics, odi_variant, output / "models" / "odi_pooled"
        )
        odi_snapshot_rows = _write_pooled_snapshots(
            output, o_matches, o_deliveries, o_players["player_id"].to_list(), route="odi_pooled"
        )
        if odi_dual:
            ensemble_seeds["odi_only"] = _copy_variant_model(
                odi_artifacts, odi_metrics, "odi_only", output / "models" / "odi_only"
            )
            _write_pooled_snapshots(
                output,
                o_matches,
                o_deliveries,
                o_players["player_id"].to_list(),
                route="odi_only",
            )
        _write_event_table(output / "state" / "event_table_odi.npz", o_deliveries)
        # Venue coordinates for live forecast fetch, filtered to venues
        # present in ODI metadata (unknown/new venue -> median path).
        venues_reference = Path(odi_venues_reference)
        if venues_reference.is_file():
            from cricket_predictor.enrichment.weather import load_venue_reference

            reference = load_venue_reference(venues_reference)
            present = set(o_matches["venue_id"].unique().to_list())
            venues_odi = {
                row["venue_id"]: {
                    "venue_id": row["venue_id"],
                    "venue_name": row["venue_name"],
                    "city": row["city"],
                    "latitude": float(row["latitude"]),
                    "longitude": float(row["longitude"]),
                    "timezone": row["timezone"],
                }
                for row in reference.iter_rows(named=True)
                if row["venue_id"] in present
            }
            (output / "data" / "venues_odi.json").write_text(json.dumps(venues_odi, sort_keys=True))
        elif odi_weather_enabled:
            raise BundleError(
                f"{venues_reference} not found; ODI weather needs the venue "
                "reference for live forecast fetch."
            )
        weather_path = (
            Path(odi_match_weather_path)
            if odi_match_weather_path
            else Path(odi_data_dir) / "match_weather_odi.parquet"
        )
        match_weather = pl.read_parquet(weather_path) if weather_path.is_file() else None
        odi_history_rows = write_history(
            output / "data",
            o_matches,
            o_deliveries,
            o_players,
            o_venues,
            prefix="history_odi",
            match_weather=match_weather,
        )
        odi_metadata = _build_pooled_metadata(
            o_matches,
            o_deliveries,
            o_players,
            o_venues,
            model_version,
            registry=ODI_COMPETITIONS,
            snapshot_label="end of 2025 (men's ODI/List A)",
        )
        # Merge metadata: competitions from both formats (each carries
        # its format), players/venues unioned by ID.
        metadata["competitions"] = metadata["competitions"] + odi_metadata["competitions"]
        players_by_id = {row["player_id"]: row for row in metadata["players"]}
        for row in odi_metadata["players"]:
            existing = players_by_id.get(row["player_id"])
            if existing is None:
                players_by_id[row["player_id"]] = row
            else:
                existing["balls_faced"] += row["balls_faced"]
                existing["balls_bowled"] += row["balls_bowled"]
                existing["last_seen"] = max(existing["last_seen"], row["last_seen"])
        metadata["players"] = sorted(
            players_by_id.values(),
            key=lambda r: (r["last_seen"], r["balls_faced"]),
            reverse=True,
        )
        venues_by_id = {row["venue_id"]: row for row in metadata["venues"]}
        for row in odi_metadata["venues"]:
            venues_by_id.setdefault(row["venue_id"], row)
        metadata["venues"] = sorted(venues_by_id.values(), key=lambda r: r["name"])
        metadata["snapshot_as_of"] = "end of 2025 (men's T20 + ODI/List A)"
        metadata["formats"] = ["T20", "ODI"]
        bundle_version = 5
        model_version = "m12-t20-odi-dual-v1" if (dual or odi_dual) else "m12-t20-odi-v1"
        metadata["model_version"] = model_version
        odi_rows = {
            "odi_matches": o_matches.height,
            "odi_deliveries": o_deliveries.height,
            "odi_players": o_players.height,
            "odi_venues": o_venues.height,
            **{f"odi_{k}": v for k, v in odi_snapshot_rows.items()},
            **{f"odi_{k}": v for k, v in odi_history_rows.items()},
        }
        del o_matches, o_deliveries, o_players, o_venues
        _release_memory()
    test_dual = False
    test_weather_enabled = False
    test_rows: dict[str, Any] = {}
    if test_data_dir is not None and test_artifact_dir is not None:
        if bundle_version != 5:
            raise BundleError(
                "Bundle v6 (Test route) builds on the v5 T20+ODI bundle; "
                "pass the ODI data/artifact dirs as well."
            )
        from cricket_predictor.competitions import TEST_COMPETITIONS
        from cricket_predictor.simulator.test_match import (
            fit_follow_on_rate,
            fit_time_budget,
        )

        test_artifacts = Path(test_artifact_dir)
        test_metrics_path = test_artifacts / "metrics.json"
        if not test_metrics_path.is_file():
            raise BundleError(
                f"{test_metrics_path} not found; run `cricket-predictor train-test` first"
            )
        test_metrics = json.loads(test_metrics_path.read_text())
        shipping_test = test_metrics.get("shipping", {})
        test_dual = bool(shipping_test.get("dual_bundle"))
        test_weather_enabled = bool(shipping_test.get("weather_enabled"))
        shipping_variant = shipping_test.get("variant", "pooled")
        t_matches, t_deliveries, t_players, t_venues = _load_bundle_tables(Path(test_data_dir))
        ensemble_seeds["test_pooled"] = _copy_variant_model(
            test_artifacts, test_metrics, shipping_variant, output / "models" / "test_pooled"
        )
        test_snapshot_rows = _write_pooled_snapshots(
            output, t_matches, t_deliveries, t_players["player_id"].to_list(), route="test_pooled"
        )
        if test_dual:
            ensemble_seeds["test_only"] = _copy_variant_model(
                test_artifacts, test_metrics, "test_only", output / "models" / "test_only"
            )
            _write_pooled_snapshots(
                output,
                t_matches,
                t_deliveries,
                t_players["player_id"].to_list(),
                route="test_only",
            )
        _write_event_table(output / "state" / "event_table_test.npz", t_deliveries)
        budgets = fit_time_budget(t_matches, t_deliveries)
        # Milestone 14 draw recalibration tables (fitted pre-2025 only;
        # 2025 rows in t_matches/t_deliveries are filtered out inside
        # fit_draw_policy). Legacy keys keep their M13 meaning so old
        # images/services load this bundle unchanged and keep M13
        # behaviour; the recalibration takes effect only when the
        # service loads state/test_draw_policy.json and passes
        # policy=... to simulate_test_match (gate-contingent).
        from cricket_predictor.simulator.test_match import fit_draw_policy

        draw_policy = fit_draw_policy(t_matches, t_deliveries)
        rng = np.random.default_rng(20261230)
        np.savez_compressed(
            output / "state" / "test_time_budget.npz",
            **{f"lost_balls_{days}day": budgets[days].lost_balls_samples[days] for days in budgets},
            **{
                f"latent_lost_balls_{days}day": draw_policy.time_models[days].sample_lost(rng, 4000)
                for days in draw_policy.time_models
            },
        )
        (output / "state" / "test_draw_policy.json").write_text(
            json.dumps(draw_policy.to_dict(), indent=2, sort_keys=True)
        )
        follow_on = fit_follow_on_rate(t_matches, t_deliveries)
        rates = {
            key: (entry["rate"] if entry["rate"] is not None else follow_on["overall_rate"])
            for key, entry in follow_on["buckets"].items()
        }
        (output / "state" / "test_follow_on.json").write_text(
            json.dumps(
                {
                    "rates": rates,
                    "fit": follow_on,
                    "model": (
                        draw_policy.follow_on_model.to_dict()
                        if draw_policy.follow_on_model
                        else None
                    ),
                },
                indent=2,
                sort_keys=True,
            )
        )
        test_metadata = _build_pooled_metadata(
            t_matches,
            t_deliveries,
            t_players,
            t_venues,
            model_version,
            registry=TEST_COMPETITIONS,
            snapshot_label="end of 2025 (men's Test/first-class)",
        )
        metadata["competitions"] = metadata["competitions"] + test_metadata["competitions"]
        players_by_id = {row["player_id"]: row for row in metadata["players"]}
        for row in test_metadata["players"]:
            existing = players_by_id.get(row["player_id"])
            if existing is None:
                players_by_id[row["player_id"]] = row
            else:
                existing["balls_faced"] += row["balls_faced"]
                existing["balls_bowled"] += row["balls_bowled"]
                existing["last_seen"] = max(existing["last_seen"], row["last_seen"])
        metadata["players"] = sorted(
            players_by_id.values(),
            key=lambda r: (r["last_seen"], r["balls_faced"]),
            reverse=True,
        )
        venues_by_id = {row["venue_id"]: row for row in metadata["venues"]}
        for row in test_metadata["venues"]:
            venues_by_id.setdefault(row["venue_id"], row)
        metadata["venues"] = sorted(venues_by_id.values(), key=lambda r: r["name"])
        metadata["snapshot_as_of"] = "end of 2025 (men's T20 + ODI/List A + Test/first-class)"
        metadata["formats"] = ["T20", "ODI", "TEST"]
        bundle_version = BUNDLE_FORMAT_VERSION
        model_version = (
            "m13-t20-odi-test-dual-v1" if (dual or odi_dual or test_dual) else "m13-t20-odi-test-v1"
        )
        metadata["model_version"] = model_version
        test_rows = {
            "test_matches": t_matches.height,
            "test_deliveries": t_deliveries.height,
            "test_players": t_players.height,
            "test_venues": t_venues.height,
            **{f"test_{k}": v for k, v in test_snapshot_rows.items()},
        }
    metadata.update(_reference_metadata())
    metadata["odi_weather_enabled"] = odi_weather_enabled
    if bundle_version == BUNDLE_FORMAT_VERSION:
        # Milestone 14 naming when the bundle actually carries M14
        # inputs (weather, expanded ensembles, or M14 feature columns);
        # a rebuild from shipped artifacts keeps the m13 name.
        m14_prefixes = ("rem_", "exp_", "venue_altitude_", "attr_", "age_", "wx_temp_morning")
        carries_m14 = odi_weather_enabled or any(
            seeds_for_route != [42, 43, 44] for seeds_for_route in ensemble_seeds.values()
        )
        if not carries_m14:
            for route in ensemble_seeds:
                encoder_path = output / "models" / route / "encoder.json"
                if encoder_path.is_file():
                    columns = json.loads(encoder_path.read_text()).get("columns", [])
                    if any(c.startswith(m14_prefixes) for c in columns):
                        carries_m14 = True
                        break
        if carries_m14:
            model_version = (
                "m14-t20-odi-test-dual-v1"
                if (dual or odi_dual or test_dual)
                else "m14-t20-odi-test-v1"
            )
            metadata["model_version"] = model_version
    (output / "data" / "metadata.json").write_text(json.dumps(metadata, sort_keys=True))

    files = {}
    for path in sorted(output.rglob("*")):
        if path.is_file():
            files[str(path.relative_to(output))] = {
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
    manifest = {
        "bundle_format_version": bundle_version,
        "model_version": model_version,
        "pooled_variant": variant,
        "dual_bundle": dual,
        "odi_dual_bundle": odi_dual,
        "test_dual_bundle": test_dual,
        "test_weather_enabled": test_weather_enabled,
        "odi_weather_enabled": odi_weather_enabled,
        "weather_source": "Open-Meteo (CC BY 4.0)",
        "ensemble_seeds": ensemble_seeds,
        # M14 draw-recalibration tables are present in the bundle
        # (state/test_draw_policy.json) but DISABLED: the 2025 gate
        # was NO-SHIP (see reports/milestone-14-model-improvements.md),
        # so the service must not load/pass the policy; policy=None
        # reproduces M13 behaviour exactly.
        "test_draw_recalibration_tables": bool(test_rows),
        "test_draw_recalibration_enabled": False,
        "competitions": [c["competition_id"] for c in metadata["competitions"]],
        "built_at": datetime.now(UTC).isoformat(),
        "snapshot_as_of": "2026-01-01 (all data through calendar 2025)",
        "sealed_season_excluded": 2026,
        "rows": {
            **t20_rows,
            **snapshot_rows,
            **history_rows,
            **odi_rows,
            **test_rows,
        },
        "files": files,
        "total_bytes": sum(entry["bytes"] for entry in files.values()),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return {
        "output_dir": str(output),
        "model_version": model_version,
        "pooled_variant": variant,
        "dual_bundle": dual,
        "odi_dual_bundle": odi_dual,
        "test_dual_bundle": test_dual,
        "test_weather_enabled": test_weather_enabled,
        "odi_weather_enabled": odi_weather_enabled,
        "ensemble_seeds": ensemble_seeds,
        "rows": manifest["rows"],
        "total_bytes": manifest["total_bytes"],
        "files": sorted(files),
    }


def build_bundle(
    data_dir: str | Path = "data/processed",
    artifact_dir: str | Path = "artifacts/milestone-4",
    output_dir: str | Path = "artifacts/serving-bundle",
    *,
    ipl_bundle_dir: str | Path | None = None,
    odi_data_dir: str | Path | None = None,
    odi_artifact_dir: str | Path | None = None,
    test_data_dir: str | Path | None = None,
    test_artifact_dir: str | Path | None = None,
    odi_venues_reference: str | Path = "data/reference/venues_odi.csv",
    odi_match_weather_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build a serving bundle; pooled artifacts produce v4, +ODI v5, +Test v7."""

    metrics_path = Path(artifact_dir) / "metrics.json"
    if metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text())
        if "shipping" in metrics and "variants" in metrics and "all" in metrics["variants"]:
            return build_pooled_bundle(
                data_dir,
                artifact_dir,
                output_dir,
                ipl_bundle_dir=ipl_bundle_dir,
                odi_data_dir=odi_data_dir,
                odi_artifact_dir=odi_artifact_dir,
                test_data_dir=test_data_dir,
                test_artifact_dir=test_artifact_dir,
                odi_venues_reference=odi_venues_reference,
                odi_match_weather_path=odi_match_weather_path,
            )
    return _build_legacy_bundle(data_dir, artifact_dir, output_dir)
