"""Data ingestion adapters."""

from cricket_predictor.ingest.cricsheet import (
    build_ipl_tables,
    download_ipl_archive,
    validate_tables,
    write_tables,
)

__all__ = [
    "build_ipl_tables",
    "download_ipl_archive",
    "validate_tables",
    "write_tables",
]
