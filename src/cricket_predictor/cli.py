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
