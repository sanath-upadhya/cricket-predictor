"""Command-line interface for Cricket Predictor data tasks."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import polars as pl

from cricket_predictor.api.bundle import build_bundle
from cricket_predictor.enrichment.ablation import train_enrichment_ablation_from_parquet
from cricket_predictor.enrichment.tracking import audit_tracking, load_tracking
from cricket_predictor.enrichment.weather import (
    attach_odi_weather_features,
    attach_test_weather_features,
    build_match_weather,
    build_odi_match_weather,
    build_test_day_weather,
    fetch_weather,
    load_venue_reference,
    weather_coverage,
)
from cricket_predictor.features.build import build_features_from_parquet
from cricket_predictor.ingest.cricsheet import (
    IPL_ARCHIVE_NAME,
    build_ipl_tables,
    build_odi_tables,
    build_t20_tables,
    download_ipl_archive,
    download_odi_archives,
    download_t20_archives,
    download_test_archives,
    source_archive_sha256,
    write_tables,
    write_test_tables,
)
from cricket_predictor.logs import configure_logging, log_event
from cricket_predictor.models.neural import train_neural_from_parquet
from cricket_predictor.models.pooled import train_odi, train_pooled, train_test
from cricket_predictor.models.train import train_baselines_from_parquet
from cricket_predictor.simulator.replay import (
    evaluate_simulator_from_parquet,
    simulate_match_from_parquet,
)

logger = logging.getLogger("cricket_predictor.cli")


def _add_training_options(parser: argparse.ArgumentParser, variants_help: str) -> None:
    """Milestone 14 training options shared by pooled/ODI/Test trainers."""
    parser.add_argument(
        "--seeds",
        default=None,
        help="Comma-separated ensemble seeds (default: 42,43,44; "
        "Milestone 14 expansion: 42,43,44,45,46)",
    )
    parser.add_argument("--variants", default=None, help=variants_help)
    parser.add_argument(
        "--feature-groups",
        default=None,
        help="Comma-separated ablation feature groups; 'shipped' is the exact "
        "shipped column preset for the format, e.g. shipped,remaining_bat,"
        "remaining_bowl or shipped,experience (default: full feature set)",
    )
    parser.add_argument(
        "--selected-epochs",
        type=int,
        default=None,
        help="Freeze final-phase epoch count (seed expansion: shipped value, "
        "so resumed seeds stay protocol-consistent)",
    )
    parser.add_argument(
        "--reference-predictions",
        default=None,
        help="Saved shipped 2025 validation_predictions.parquet to gate "
        "against (no comparator variant training required)",
    )
    parser.add_argument(
        "--reference-prefix",
        default=None,
        help="Reference probability column prefix, e.g. pooled_all (T20) or "
        "pooled_pooled (ODI/Test)",
    )
    parser.add_argument(
        "--no-baselines",
        action="store_true",
        help="Skip phase/logistic baselines (Milestone 14 ablation runs)",
    )


def _training_kwargs(args: argparse.Namespace) -> dict:
    return {
        "seeds": (
            tuple(int(seed) for seed in args.seeds.split(",") if seed.strip())
            if args.seeds
            else (42, 43, 44)
        ),
        "variants": (
            tuple(v.strip() for v in args.variants.split(",") if v.strip())
            if args.variants
            else None
        ),
        "feature_groups": (
            tuple(g.strip() for g in args.feature_groups.split(",") if g.strip())
            if args.feature_groups
            else None
        ),
        "selected_epochs_override": args.selected_epochs,
        "reference_predictions": args.reference_predictions,
        "reference_prefix": args.reference_prefix,
        "baselines": not args.no_baselines,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cricket-predictor")
    subparsers = parser.add_subparsers(dest="command", required=True)

    download = subparsers.add_parser("download-ipl", help="Download the Cricsheet IPL archive")
    download.add_argument("--raw-dir", default="data/raw")

    build = subparsers.add_parser("build-ipl", help="Build canonical IPL Parquet tables")
    build.add_argument("--source", default=f"data/raw/{IPL_ARCHIVE_NAME}")
    build.add_argument("--output-dir", default="data/processed")

    all_parser = subparsers.add_parser(
        "download-and-build-ipl", help="Download the IPL archive, then build Parquet tables"
    )
    all_parser.add_argument("--raw-dir", default="data/raw")
    all_parser.add_argument("--output-dir", default="data/processed")

    download_t20 = subparsers.add_parser(
        "download-t20", help="Download all pooled men's T20 Cricsheet archives"
    )
    download_t20.add_argument("--raw-dir", default="data/raw")

    build_t20 = subparsers.add_parser(
        "build-t20", help="Build canonical pooled men's T20 Parquet tables"
    )
    build_t20.add_argument("--raw-dir", default="data/raw")
    build_t20.add_argument("--output-dir", default="data/processed-t20")

    download_odi = subparsers.add_parser(
        "download-odi", help="Download all men's ODI/List A Cricsheet archives"
    )
    download_odi.add_argument("--raw-dir", default="data/raw")

    build_odi = subparsers.add_parser(
        "build-odi", help="Build canonical men's ODI/List A Parquet tables"
    )
    build_odi.add_argument("--raw-dir", default="data/raw")
    build_odi.add_argument("--output-dir", default="data/processed-odi")

    download_test = subparsers.add_parser(
        "download-test", help="Download men's Test + multi-day Cricsheet archives"
    )
    download_test.add_argument("--raw-dir", default="data/raw")

    build_test = subparsers.add_parser(
        "build-test", help="Build canonical men's Test/first-class Parquet tables"
    )
    build_test.add_argument("--raw-dir", default="data/raw")
    build_test.add_argument("--output-dir", default="data/processed-test")

    features = subparsers.add_parser(
        "build-features", help="Build point-in-time features from canonical Parquet tables"
    )
    features.add_argument("--input-dir", default="data/processed")
    features.add_argument("--output-dir", default="data/processed")
    features.add_argument(
        "--before-date",
        default=None,
        help="Exclude matches on/after this ISO date in the scan "
        "(e.g. 2026-01-01 keeps the sealed season unloaded)",
    )

    train = subparsers.add_parser(
        "train-baselines",
        help="Train M0-M3 baselines/LightGBM on pre-2025 data, validate on 2025",
    )
    train.add_argument("--input", default="data/processed/features.parquet")
    train.add_argument("--output-dir", default="artifacts/milestone-3")
    train.add_argument("--report-path", default="reports/milestone-3-baselines.md")

    neural = subparsers.add_parser(
        "train-neural",
        help="Train the Milestone 4 neural model (requires the 'neural' extra: PyTorch)",
    )
    neural.add_argument("--input", default="data/processed/features.parquet")
    neural.add_argument("--output-dir", default="artifacts/milestone-4")
    neural.add_argument("--report-path", default="reports/milestone-4-neural.md")
    neural.add_argument(
        "--seeds",
        default="42,43,44",
        help="Comma-separated ensemble seeds (default: 42,43,44)",
    )
    neural.add_argument("--max-epochs", type=int, default=None, help="Inner epoch cap")
    neural.add_argument("--patience", type=int, default=None, help="Early-stopping patience")
    neural.add_argument("--batch-size", type=int, default=None)
    neural.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Cap PyTorch CPU threads (default: PyTorch default)",
    )
    neural.add_argument(
        "--milestone3-predictions",
        default="artifacts/milestone-3/validation_predictions.parquet",
        help="Milestone 3 validation predictions for the logistic comparison",
    )
    pooled = subparsers.add_parser(
        "train-pooled",
        help="Train Milestone 8 pooled men's T20 variants (2026 sealed)",
    )
    pooled.add_argument("--input", default="data/processed-t20/features.parquet")
    pooled.add_argument("--output-dir", default="artifacts/milestone-8")
    pooled.add_argument("--threads", type=int, default=4)
    pooled.add_argument(
        "--ipl-reference",
        default="artifacts/milestone-4/validation_predictions.parquet",
        help="Milestone 4 IPL 2025 predictions for the non-inferiority gate",
    )
    _add_training_options(pooled, "Comma-separated subset of all,restricted")

    odi = subparsers.add_parser(
        "train-odi",
        help="Train men's ODI/List A models (pooled vs ODI-only, predeclared gate)",
    )
    odi.add_argument("--input", default="data/processed-odi/features.parquet")
    odi.add_argument(
        "--weather-input",
        default=None,
        help="Features parquet with ODI weather columns (build-odi-weather-"
        "features output); when given, the pooled_weather variant is trained",
    )
    odi.add_argument("--output-dir", default="artifacts/milestone-12")
    odi.add_argument("--threads", type=int, default=4)
    _add_training_options(odi, "Comma-separated subset of pooled,odi_only,pooled_weather")

    test_model = subparsers.add_parser(
        "train-test",
        help="Train men's Test/first-class models (pooled vs Test-only vs "
        "pooled+weather, predeclared gates; 2026 sealed)",
    )
    test_model.add_argument("--input", default="data/processed-test/features.parquet")
    test_model.add_argument(
        "--weather-input",
        default=None,
        help="Features parquet with Test weather columns; when given, the "
        "pooled_weather variant is trained from it",
    )
    test_model.add_argument("--output-dir", default="artifacts/milestone-13")
    test_model.add_argument("--threads", type=int, default=4)
    _add_training_options(test_model, "Comma-separated subset of pooled,test_only,pooled_weather")

    evaluate = subparsers.add_parser(
        "evaluate-simulator",
        help="Replay eligible 2025 innings through the simulator (Milestone 5)",
    )
    evaluate.add_argument("--data-dir", default="data/processed")
    evaluate.add_argument("--output-dir", default="artifacts/milestone-5")
    evaluate.add_argument("--report-path", default="reports/milestone-5-simulator.md")
    evaluate.add_argument("--sims-per-innings", type=int, default=1000)
    evaluate.add_argument("--seed", type=int, default=42)
    evaluate.add_argument("--threads", type=int, default=2)
    evaluate.add_argument("--timing-sims", type=int, default=10_000)

    simulate_parser = subparsers.add_parser(
        "simulate",
        help="Simulate one historical innings (seasons up to 2025) from its start",
    )
    simulate_parser.add_argument("--match-id", required=True)
    simulate_parser.add_argument("--innings", type=int, default=1)
    simulate_parser.add_argument(
        "--predictor", choices=("phase", "logistic", "neural"), default="phase"
    )
    simulate_parser.add_argument("--sims", type=int, default=10_000)
    simulate_parser.add_argument("--seed", type=int, default=42)
    simulate_parser.add_argument("--data-dir", default="data/processed")
    simulate_parser.add_argument("--threads", type=int, default=2)

    fetch_weather_parser = subparsers.add_parser(
        "fetch-weather",
        help="Fetch historical hourly weather for match venues (Milestone 6)",
    )
    fetch_weather_parser.add_argument(
        "--source", choices=("open-meteo", "nasa-power"), default="open-meteo"
    )
    fetch_weather_parser.add_argument("--data-dir", default="data/processed")
    fetch_weather_parser.add_argument("--cache-dir", default="data/raw/weather")
    fetch_weather_parser.add_argument("--venue-reference", default="data/reference/venues.csv")
    fetch_weather_parser.add_argument(
        "--pad-after-days",
        type=int,
        default=1,
        help="Days of hourly weather after match start (6 for multi-day Tests)",
    )

    build_weather = subparsers.add_parser(
        "build-weather-features",
        help="Build per-match weather features from cached hourly weather",
    )
    build_weather.add_argument("--data-dir", default="data/processed")
    build_weather.add_argument("--hourly", default="data/raw/weather/hourly_open-meteo.parquet")
    build_weather.add_argument("--output", default="artifacts/milestone-6/match_weather.parquet")
    build_weather.add_argument("--venue-reference", default="data/reference/venues.csv")

    build_test_weather = subparsers.add_parser(
        "build-test-weather-features",
        help="Build per-day Test weather features and attach to features (Milestone 13)",
    )
    build_test_weather.add_argument("--data-dir", default="data/processed-test")
    build_test_weather.add_argument(
        "--hourly", default="data/raw/weather-test/hourly_open-meteo.parquet"
    )
    build_test_weather.add_argument("--venue-reference", default="data/reference/venues_test.csv")

    build_odi_weather = subparsers.add_parser(
        "build-odi-weather-features",
        help="Build per-match ODI weather features (11:00 anchor) and attach "
        "to features (Milestone 14)",
    )
    build_odi_weather.add_argument("--data-dir", default="data/processed-odi")
    build_odi_weather.add_argument(
        "--hourly", default="data/raw/weather-odi/hourly_open-meteo.parquet"
    )
    build_odi_weather.add_argument("--venue-reference", default="data/reference/venues_odi.csv")

    audit = subparsers.add_parser(
        "audit-tracking",
        help="Audit cricinfo_tracking.csv coverage against IPL deliveries",
    )
    audit.add_argument("--data-dir", default="data/processed")
    audit.add_argument("--tracking", default="data/raw/ari/cricinfo_tracking.csv")

    ablation = subparsers.add_parser(
        "train-enrichment-ablation",
        help="Run Milestone 6 weather/tracking neural ablations (2026 sealed)",
    )
    ablation.add_argument("--data-dir", default="data/processed")
    ablation.add_argument("--weather-hourly", default="data/raw/weather/hourly_open-meteo.parquet")
    ablation.add_argument("--weather-source-note", default="")
    ablation.add_argument("--tracking", default="data/raw/ari/cricinfo_tracking.csv")
    ablation.add_argument("--output-dir", default="artifacts/milestone-6")
    ablation.add_argument("--report-path", default="reports/milestone-6-weather-tracking.md")
    ablation.add_argument("--threads", type=int, default=2)

    bundle = subparsers.add_parser(
        "build-bundle",
        help="Build the multi-format serving bundle (format v7: pooled T20 + men's "
        "ODI/List A + men's Test/first-class, with what-if history for "
        "limited overs) from Milestone 8 + 12 + 13 artifacts; --no-test "
        "builds v5, --no-odi builds the T20-only v4 bundle; pass "
        "--data-dir data/processed --artifact-dir artifacts/milestone-4 "
        "for the legacy IPL-only v2 bundle",
    )
    bundle.add_argument("--data-dir", default="data/processed-t20")
    bundle.add_argument("--artifact-dir", default="artifacts/milestone-8")
    bundle.add_argument("--output-dir", default="artifacts/serving-bundle-v6")
    bundle.add_argument("--odi-data-dir", default="data/processed-odi")
    bundle.add_argument("--odi-artifact-dir", default="artifacts/milestone-12")
    bundle.add_argument("--no-odi", action="store_true", help="Build T20-only v4 bundle")
    bundle.add_argument("--test-data-dir", default="data/processed-test")
    bundle.add_argument("--test-artifact-dir", default="artifacts/milestone-13")
    bundle.add_argument("--no-test", action="store_true", help="Build v5 without the Test route")
    bundle.add_argument(
        "--ipl-bundle-dir",
        default=None,
        help="Previous IPL-only bundle (required for dual-bundle design)",
    )
    bundle.add_argument(
        "--odi-venues-reference",
        default="data/reference/venues_odi.csv",
        help="ODI venue coordinates shipped as data/venues_odi.json (v7)",
    )
    bundle.add_argument(
        "--odi-match-weather",
        default=None,
        help="Per-match ODI weather parquet for what-if history "
        "(default: <odi-data-dir>/match_weather_odi.parquet if present)",
    )

    serve = subparsers.add_parser(
        "serve", help="Serve the web app API (requires the 'api' and 'neural' extras)"
    )
    serve.add_argument("--bundle-dir", default="artifacts/serving-bundle")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=3400)
    serve.add_argument("--static-dir", default="frontend/dist")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    configure_logging("cricket-cli")
    started = time.monotonic()
    log_event(logger, logging.INFO, "job.started", f"{args.command} started", command=args.command)
    try:
        code = _run(args)
    except Exception as exc:
        # Python prints the traceback itself once this is re-raised.
        log_event(
            logger,
            logging.ERROR,
            "job.failed",
            f"{args.command} failed",
            command=args.command,
            error_type=type(exc).__name__,
            error=str(exc),
            duration_seconds=round(time.monotonic() - started, 1),
        )
        raise
    log_event(
        logger,
        logging.INFO,
        "job.completed",
        f"{args.command} completed",
        command=args.command,
        duration_seconds=round(time.monotonic() - started, 1),
    )
    return code


def _run(args: argparse.Namespace) -> int:
    if args.command == "download-ipl":
        print(json.dumps(download_ipl_archive(args.raw_dir), indent=2, sort_keys=True))
        return 0
    if args.command == "download-t20":
        manifest = download_t20_archives(args.raw_dir)
        print(
            json.dumps(
                {
                    "competitions": len(manifest["competitions"]),
                    "bytes": sum(e["bytes"] for e in manifest["competitions"]),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.command == "download-odi":
        manifest = download_odi_archives(args.raw_dir)
        print(
            json.dumps(
                {
                    "competitions": len(manifest["competitions"]),
                    "bytes": sum(e["bytes"] for e in manifest["competitions"]),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.command == "build-odi":
        tables, build_report = build_odi_tables(args.raw_dir)
        report = write_tables(tables, args.output_dir, extra_report=build_report)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    if args.command == "build-t20":
        tables, build_report = build_t20_tables(args.raw_dir)
        report = write_tables(tables, args.output_dir, extra_report=build_report)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    if args.command == "download-test":
        manifest = download_test_archives(args.raw_dir)
        print(
            json.dumps(
                {
                    "competitions": len(manifest["competitions"]),
                    "bytes": sum(e["bytes"] for e in manifest["competitions"]),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.command == "build-test":
        report = write_test_tables(args.raw_dir, args.output_dir)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    if args.command == "build-features":
        from datetime import date as _date

        report = build_features_from_parquet(
            args.input_dir,
            args.output_dir,
            before_date=_date.fromisoformat(args.before_date) if args.before_date else None,
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    if args.command == "train-baselines":
        summary = train_baselines_from_parquet(args.input, args.output_dir, args.report_path)
        headline = {
            "train_rows": summary["train_rows"],
            "validation_rows": summary["validation_rows"],
            "log_loss": {name: metrics["log_loss"] for name, metrics in summary["results"].items()},
            "report_path": summary["report_path"],
            "output_dir": summary["output_dir"],
            "runtime_seconds": summary["runtime_seconds"],
        }
        print(json.dumps(headline, indent=2, sort_keys=True))
        return 0
    if args.command == "train-neural":
        summary = train_neural_from_parquet(
            args.input,
            args.output_dir,
            args.report_path,
            seeds=tuple(int(seed) for seed in args.seeds.split(",") if seed.strip()),
            max_epochs=args.max_epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            threads=args.threads,
            milestone3_predictions_path=args.milestone3_predictions,
        )
        headline = {
            "train_rows": summary["train_rows"],
            "validation_rows": summary["validation_rows"],
            "log_loss": {
                variant: summary["variants"][variant]["metrics"]["log_loss"]
                for variant in summary["variants"]
            },
            "logistic_log_loss": summary["reference_metrics"]["M2 logistic"]["log_loss"],
            "gate_passed": summary["gate_passed"],
            "report_path": summary["report_path"],
            "output_dir": summary["output_dir"],
            "runtime_seconds": summary["runtime_seconds"],
        }
        print(json.dumps(headline, indent=2, sort_keys=True))
        return 0
    if args.command == "train-pooled":
        kwargs = _training_kwargs(args)
        variants = kwargs.pop("variants") or ("all", "restricted")
        summary = train_pooled(
            args.input,
            args.output_dir,
            variants=variants,
            threads=args.threads,
            ipl_reference_predictions=args.ipl_reference,
            **kwargs,
        )
        print(
            json.dumps(
                {
                    "variants": {
                        v: summary["variants"][v]["metrics"]["log_loss"]
                        for v in summary["variants"]
                    },
                    "ipl_gate": summary.get("ipl_gate"),
                    "reference_gate": summary.get("reference_gate"),
                    "seed_subset_gate": summary.get("seed_subset_gate"),
                    "shipping": summary["shipping"],
                    "runtime_seconds": summary["runtime_seconds"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.command == "train-odi":
        summary = train_odi(
            args.input,
            args.output_dir,
            threads=args.threads,
            weather_features_path=args.weather_input,
            **_training_kwargs(args),
        )
        print(
            json.dumps(
                {
                    "variants": {
                        v: summary["variants"][v]["metrics"]["log_loss"]
                        for v in summary["variants"]
                    },
                    "odi_gate": summary.get("odi_gate"),
                    "reference_gate": summary.get("reference_gate"),
                    "seed_subset_gate": summary.get("seed_subset_gate"),
                    "shipping": summary["shipping"],
                    "runtime_seconds": summary["runtime_seconds"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.command == "train-test":
        summary = train_test(
            args.input,
            args.output_dir,
            threads=args.threads,
            weather_features_path=args.weather_input,
            **_training_kwargs(args),
        )
        print(
            json.dumps(
                {
                    "variants": {
                        v: summary["variants"][v]["metrics"]["log_loss"]
                        for v in summary["variants"]
                    },
                    "test_gate": summary.get("test_gate"),
                    "weather_gate": summary.get("weather_gate"),
                    "reference_gate": summary.get("reference_gate"),
                    "seed_subset_gate": summary.get("seed_subset_gate"),
                    "shipping": summary.get("shipping"),
                    "runtime_seconds": summary["runtime_seconds"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.command == "evaluate-simulator":
        summary = evaluate_simulator_from_parquet(
            args.data_dir,
            args.output_dir,
            args.report_path,
            sims_per_innings=args.sims_per_innings,
            seed=args.seed,
            threads=args.threads,
            timing_sims=args.timing_sims,
        )
        headline = {
            "n_eligible_innings": summary["n_eligible_innings"],
            "sims_per_innings": summary["sims_per_innings"],
            "neural_coverage_80": summary["neural"]["metrics"]["coverage_80"],
            "phase_coverage_80": summary["phase"]["metrics"]["coverage_80"],
            "assembler_max_abs_diff": summary["assembler_validation"]["max_numeric_abs_diff"],
            "timings_seconds": summary["timings_seconds"],
            "report_path": summary["report_path"],
            "output_dir": summary["output_dir"],
            "runtime_seconds": summary["runtime_seconds"],
        }
        print(json.dumps(headline, indent=2, sort_keys=True))
        return 0
    if args.command == "simulate":
        summary = simulate_match_from_parquet(
            args.match_id,
            innings_number=args.innings,
            predictor_name=args.predictor,
            n_sims=args.sims,
            seed=args.seed,
            data_dir=args.data_dir,
            threads=args.threads,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if args.command == "fetch-weather":
        matches = pl.read_parquet(Path(args.data_dir) / "matches.parquet")
        venues = load_venue_reference(args.venue_reference)
        summary = fetch_weather(
            matches,
            venues,
            cache_dir=args.cache_dir,
            source=args.source,
            pad_after_days=args.pad_after_days,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if args.command == "build-weather-features":
        matches = pl.read_parquet(Path(args.data_dir) / "matches.parquet")
        venues = load_venue_reference(args.venue_reference)
        hourly = pl.read_parquet(args.hourly)
        match_weather = build_match_weather(matches, hourly, venues)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        match_weather.write_parquet(output)
        summary = weather_coverage(match_weather)
        summary["output"] = str(output)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if args.command == "build-test-weather-features":
        data_dir = Path(args.data_dir)
        matches = pl.read_parquet(data_dir / "matches.parquet")
        venues = load_venue_reference(args.venue_reference)
        hourly = pl.read_parquet(args.hourly)
        day_weather = build_test_day_weather(matches, hourly, venues)
        day_weather.write_parquet(data_dir / "test_day_weather.parquet")
        attached = attach_test_weather_features(
            pl.scan_parquet(data_dir / "features.parquet"), day_weather
        )
        attached.sink_parquet(data_dir / "features_weather.parquet", compression="zstd")
        coverage = (
            pl.scan_parquet(data_dir / "features_weather.parquet")
            .filter(pl.col("match_date").dt.year() <= 2025)
            .select(pl.col("wx_available").mean().alias("row_coverage"), pl.len().alias("rows"))
            .collect()
        )
        summary = {
            "day_weather_rows": day_weather.height,
            "day_coverage": float(day_weather["wx_available"].mean()),
            "feature_row_coverage_pre2026": float(coverage["row_coverage"][0]),
            "rows_pre2026": int(coverage["rows"][0]),
            "output": str(data_dir / "features_weather.parquet"),
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if args.command == "build-odi-weather-features":
        data_dir = Path(args.data_dir)
        matches = pl.read_parquet(data_dir / "matches.parquet")
        venues = load_venue_reference(args.venue_reference)
        hourly = pl.read_parquet(args.hourly)
        match_weather = build_odi_match_weather(matches, hourly, venues)
        match_weather.write_parquet(data_dir / "match_weather_odi.parquet")
        attached = attach_odi_weather_features(
            pl.scan_parquet(data_dir / "features.parquet"), match_weather
        )
        attached.sink_parquet(data_dir / "features_weather.parquet", compression="zstd")
        coverage = (
            pl.scan_parquet(data_dir / "features_weather.parquet")
            .filter(pl.col("match_date").dt.year() <= 2025)
            .select(pl.col("wx_available").mean().alias("row_coverage"), pl.len().alias("rows"))
            .collect()
        )
        summary = {
            **weather_coverage(match_weather),
            "feature_row_coverage_pre2026": float(coverage["row_coverage"][0]),
            "rows_pre2026": int(coverage["rows"][0]),
            "output": str(data_dir / "features_weather.parquet"),
            "match_weather_output": str(data_dir / "match_weather_odi.parquet"),
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if args.command == "audit-tracking":
        features = (
            pl.scan_parquet(Path(args.data_dir) / "features.parquet")
            .filter((pl.col("season_start_year") <= 2025) & (~pl.col("is_super_over")))
            .collect()
        )
        tracking = load_tracking(args.tracking, match_ids=features["match_id"].unique().to_list())
        print(json.dumps(audit_tracking(features, tracking), indent=2, sort_keys=True, default=str))
        return 0
    if args.command == "train-enrichment-ablation":
        summary = train_enrichment_ablation_from_parquet(
            data_dir=args.data_dir,
            weather_hourly_path=args.weather_hourly,
            weather_source_note=args.weather_source_note,
            tracking_path=args.tracking,
            output_dir=args.output_dir,
            report_path=args.report_path,
            threads=args.threads,
        )
        headline = {
            "reference_log_loss": summary["reference_metrics"]["log_loss"],
            "variants": {
                name: {
                    "neural_log_loss": entry["neural"]["metrics"]["log_loss"],
                    "gate_enabled": entry["gate"]["enabled"],
                }
                for name, entry in summary["variants"].items()
            },
            "combined": (
                {
                    "neural_log_loss": summary["combined"]["neural"]["metrics"]["log_loss"],
                    "gate_enabled": summary["combined"]["gate"]["enabled"],
                }
                if summary["combined"]
                else None
            ),
            "report_path": summary["report_path"],
            "output_dir": summary["output_dir"],
            "runtime_seconds": summary["runtime_seconds"],
        }
        print(json.dumps(headline, indent=2, sort_keys=True))
        return 0
    if args.command == "build-bundle":
        summary = build_bundle(
            args.data_dir,
            args.artifact_dir,
            args.output_dir,
            ipl_bundle_dir=args.ipl_bundle_dir,
            odi_data_dir=None if args.no_odi else args.odi_data_dir,
            odi_artifact_dir=None if args.no_odi else args.odi_artifact_dir,
            test_data_dir=None if (args.no_odi or args.no_test) else args.test_data_dir,
            test_artifact_dir=None if (args.no_odi or args.no_test) else args.test_artifact_dir,
            odi_venues_reference=args.odi_venues_reference,
            odi_match_weather_path=args.odi_match_weather,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if args.command == "serve":
        import os

        try:
            import uvicorn
        except ImportError as exc:
            raise SystemExit(
                "uvicorn is not installed; install the api extra: "
                "pip install 'cricket-predictor[api,neural]'"
            ) from exc
        os.environ["CRICKET_BUNDLE_DIR"] = args.bundle_dir
        os.environ["CRICKET_STATIC_DIR"] = args.static_dir
        uvicorn.run("cricket_predictor.api.app:app", host=args.host, port=args.port, workers=1)
        return 0
    if args.command == "download-and-build-ipl":
        manifest = download_ipl_archive(args.raw_dir)
        print(json.dumps(manifest, indent=2, sort_keys=True))
        source = Path(args.raw_dir) / IPL_ARCHIVE_NAME
        output_dir = args.output_dir
    else:
        source = Path(args.source)
        output_dir = args.output_dir

    tables = build_ipl_tables(source)
    report = write_tables(tables, output_dir)
    report["source"] = str(source)
    report["source_sha256"] = source_archive_sha256(source) if source.is_file() else None
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
