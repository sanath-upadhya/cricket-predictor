"""Milestone 6 enrichment: weather and Cricinfo tracking ablations.

Both enrichments are off by default and remain so unless they pass the
predeclared gate in ``ablation.py`` (improved 2025 log loss with the
match-level bootstrap CI entirely below zero, calibration not
materially worse). Tracking additionally stays flag-gated pending the
licensing decision in PLAN.md Section 13.
"""

from cricket_predictor.enrichment.tracking import (
    TRACKING_FEATURE_COLUMNS,
    audit_tracking,
    build_tracking_features,
    load_tracking,
)
from cricket_predictor.enrichment.weather import (
    ODI_MATCH_WEATHER_COLUMNS,
    ODI_WEATHER_FEATURE_COLUMNS,
    WEATHER_FEATURE_COLUMNS,
    OdiWeatherProvider,
    attach_odi_weather_features,
    attach_weather_features,
    build_match_weather,
    build_odi_match_weather,
    fetch_odi_forecast_weather,
    fetch_weather,
    load_venue_reference,
    odi_weather_enabled,
)

__all__ = [
    "ODI_MATCH_WEATHER_COLUMNS",
    "ODI_WEATHER_FEATURE_COLUMNS",
    "TRACKING_FEATURE_COLUMNS",
    "WEATHER_FEATURE_COLUMNS",
    "OdiWeatherProvider",
    "attach_odi_weather_features",
    "attach_weather_features",
    "audit_tracking",
    "build_match_weather",
    "build_odi_match_weather",
    "build_tracking_features",
    "fetch_odi_forecast_weather",
    "fetch_weather",
    "load_tracking",
    "load_venue_reference",
    "odi_weather_enabled",
]
