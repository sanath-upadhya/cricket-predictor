"""Command-line interface for Cricket Predictor data tasks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cricket_predictor.features.build import build_features_from_parquet
from cricket_predictor.ingest.cricsheet import (
    IPL_ARCHIVE_NAME,
    build_ipl_tables,
    download_ipl_archive,
    source_archive_sha256,
    write_tables,
)
from cricket_predictor.models.neural import train_neural_from_parquet
from cricket_predictor.models.train import train_baselines_from_parquet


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

    features = subparsers.add_parser(
        "build-features", help="Build point-in-time features from canonical Parquet tables"
    )
    features.add_argument("--input-dir", default="data/processed")
    features.add_argument("--output-dir", default="data/processed")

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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "download-ipl":
        print(json.dumps(download_ipl_archive(args.raw_dir), indent=2, sort_keys=True))
        return 0
    if args.command == "build-features":
        report = build_features_from_parquet(args.input_dir, args.output_dir)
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
