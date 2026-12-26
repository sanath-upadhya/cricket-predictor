"""Milestone 6 enrichment tests: synthetic fixtures, no network."""

from __future__ import annotations

import io
import json
import urllib.error
from datetime import date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from cricket_predictor.enrichment.ablation import gate_verdict
from cricket_predictor.enrichment.tracking import (
    TRACKING_FEATURE_COLUMNS,
    audit_tracking,
    build_tracking_features,
)
from cricket_predictor.enrichment.weather import (
    WEATHER_FEATURE_COLUMNS,
    WeatherRateLimitError,
    _http_get_json,
    attach_weather_features,
    build_match_weather,
    fetch_windows,
    load_venue_reference,
    parse_nasa_power,
    parse_open_meteo,
)

VENUE = {
    "venue_id": "v1",
    "venue_name": "Test Stadium",
    "city": "Kolkata",
    "latitude": 22.5626,
    "longitude": 88.363,
    "timezone": "Asia/Kolkata",
}


def _matches() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "match_id": ["m1", "m2", "m3"],
            "venue_id": ["v1", "v1", "v1"],
            "match_date": [date(2025, 3, 22), date(2025, 3, 25), date(2026, 3, 22)],
        }
    )


def test_venue_reference_complete_and_valid():
    venues = load_venue_reference("data/reference/venues.csv")
    assert venues.height == 36
    assert venues["latitude"].is_between(-90, 90).all()
    assert venues["longitude"].is_between(-180, 180).all()
    # Overseas venues carry their local timezones.
    timezones = set(venues["timezone"].to_list())
    assert {"Asia/Kolkata", "Asia/Dubai", "Africa/Johannesburg"} <= timezones


def test_fetch_windows_exclude_sealed_2026_and_merge():
    windows = fetch_windows(_matches())
    assert windows  # 2025 matches generate windows
    assert all(window["end"] <= date(2025, 12, 31) for window in windows)
    assert all(window["start"] <= date(2025, 3, 22) - timedelta(days=4) for window in windows)


def test_parse_open_meteo_converts_local_to_utc():
    payload = {
        "hourly": {
            "time": ["2025-03-22T19:00", "2025-03-22T20:00"],
            "temperature_2m": [30.0, 29.0],
            "relative_humidity_2m": [60.0, 65.0],
            "dew_point_2m": [21.0, 21.5],
            "precipitation": [0.0, 0.0],
            "cloud_cover": [10.0, 20.0],
            "surface_pressure": [1008.0, 1008.5],
            "wind_speed_10m": [3.0, 2.5],
            "wind_direction_10m": [180.0, 190.0],
            "wind_gusts_10m": [6.0, 5.0],
        }
    }
    hourly = parse_open_meteo(payload, VENUE)
    # 19:00 IST = 13:30 UTC.
    assert hourly["timestamp_utc"][0] == datetime(2025, 3, 22, 13, 30)
    assert hourly["temperature_c"].to_list() == [30.0, 29.0]


def test_parse_nasa_power_fill_and_pressure_units():
    payload = {
        "properties": {
            "parameter": {
                "T2M": {"2025032213": 30.0, "2025032214": -999.0},
                "RH2M": {"2025032213": 60.0, "2025032214": 62.0},
                "T2MDEW": {"2025032213": 21.0, "2025032214": 21.0},
                "PRECTOTCORR": {"2025032213": 0.0, "2025032214": 0.0},
                "CLOUD_AMT": {"2025032213": 10.0, "2025032214": 10.0},
                "PS": {"2025032213": 100.8, "2025032214": 100.9},
                "WS10M": {"2025032213": 3.0, "2025032214": 3.0},
                "WD10M": {"2025032213": 180.0, "2025032214": 180.0},
            }
        }
    }
    hourly = parse_nasa_power(payload, VENUE)
    assert hourly["temperature_c"].to_list() == [30.0, None]
    assert hourly["pressure_hpa"].to_list() == [1008.0, 1009.0]
    assert hourly["wind_gusts_ms"].null_count() == 2


def test_long_rate_limit_stops_fetch():
    def opener(request, timeout=None):
        raise urllib.error.HTTPError(
            request.full_url,
            429,
            "Too Many Requests",
            hdrs={"Retry-After": "20788"},
            fp=io.BytesIO(b"{}"),
        )

    with pytest.raises(WeatherRateLimitError):
        _http_get_json("https://example.invalid", "open-meteo", opener=opener, sleep=lambda s: None)


def _hourly_fixture() -> pl.DataFrame:
    # Four days of hourly data ending on match day, UTC. Kolkata is
    # UTC+5:30, so local hour h on 2025-03-22 is (h-5.5) UTC.
    rows = []
    start = datetime(2025, 3, 19, 0, 0)
    for i in range(4 * 24):
        stamp = start + timedelta(hours=i)
        local_hour = (stamp + timedelta(hours=5, minutes=30)).hour
        rows.append(
            {
                "venue_id": "v1",
                "timestamp_utc": stamp,
                "temperature_c": 25.0 + local_hour / 2.0,
                "relative_humidity_pct": 40.0 + local_hour,
                "dew_point_c": 20.0,
                "precipitation_mm": 1.0 if stamp < datetime(2025, 3, 22) else 0.0,
                "cloud_cover_pct": 10.0,
                "pressure_hpa": 1008.0,
                "wind_speed_ms": 3.0,
                "wind_direction_deg": 180.0,
                "wind_gusts_ms": None,
            }
        )
    return pl.DataFrame(rows)


def test_match_weather_anchored_before_assumed_start():
    venues = pl.DataFrame([VENUE])
    match_weather = build_match_weather(_matches(), _hourly_fixture(), venues)
    # 2026 match is sealed out of match-weather construction.
    assert match_weather["match_id"].to_list() == ["m1", "m2"]
    row = match_weather.filter(pl.col("match_id") == "m1").to_dicts()[0]
    assert row["wx_available"] == 1.0
    # Humidity rises through the day in the fixture.
    assert row["wx_humidity_rise_pct"] > 0
    assert row["wx_dew_spread_evening_c"] == pytest.approx(
        row["wx_temp_evening_c"] - row["wx_dew_point_evening_c"]
    )
    # Precipitation only fell before match day: prior-72h > prior-6h = 0.
    assert row["wx_precip_prev_6h_mm"] == 0.0
    assert row["wx_precip_prev_72h_mm"] > row["wx_precip_prev_24h_mm"] >= 0.0
    # Second match has no hourly coverage on its day.
    row2 = match_weather.filter(pl.col("match_id") == "m2").to_dicts()[0]
    assert row2["wx_available"] == 0.0
    assert row2["wx_temp_evening_c"] is None


def test_attach_weather_interactions_and_missing_match():
    venues = pl.DataFrame([VENUE])
    match_weather = build_match_weather(_matches(), _hourly_fixture(), venues)
    features = pl.DataFrame(
        {
            "match_id": ["m1", "m1", "m3"],
            "innings_number": [1, 2, 2],
        }
    )
    attached = attach_weather_features(features, match_weather)
    assert set(WEATHER_FEATURE_COLUMNS) <= set(attached.columns)
    first, second, sealed = attached.to_dicts()
    assert first["wx_humidity_x_innings2"] == 0.0
    assert second["wx_humidity_x_innings2"] == second["wx_humidity_evening_pct"]
    assert sealed["wx_available"] == 0.0
    assert sealed["wx_temp_evening_c"] is None


def _tracking_fixture() -> tuple[pl.DataFrame, pl.DataFrame]:
    features = pl.DataFrame(
        {
            "match_id": ["m1", "m1", "m2", "m2", "m3"],
            "match_date": [
                date(2025, 3, 22),
                date(2025, 3, 22),
                date(2025, 3, 22),  # same date as m1: shared snapshot
                date(2025, 3, 22),
                date(2025, 3, 25),
            ],
            "season_start_year": [2025] * 5,
            "innings_index": [1, 1, 1, 1, 1],
            "delivery_index_in_innings": [1, 2, 1, 2, 1],
            "striker_id": ["bat1", "bat1", "bat1", "bat1", "bat1"],
            "bowler_id": ["bowl1"] * 5,
        }
    )
    tracking = pl.DataFrame(
        {
            "match_id": ["m1", "m1", "m2", "m2", "m3"],
            "innings": [1, 1, 1, 1, 1],
            "delivery_number": [1, 2, 1, 2, 1],
            "ball_line": ["on the stumps", "outside offstump", "down leg", "down leg", "down leg"],
            "ball_length": ["yorker", "full", "short", "short", "short"],
            "shot_played": ["flick", "cover drive", "pull", "pull", "pull"],
            "shot_control": [
                "in control",
                "not in control",
                "in control",
                "in control",
                "in control",
            ],
            "wagon_x": [1, 2, 3, 4, 5],
            "wagon_y": [1, 2, 3, 4, 5],
            "wagon_in_ring": [True, False, True, True, True],
            "shot_direction": ["mid wicket", "cover", "square leg", "square leg", "square leg"],
            "ball_timestamp": [None] * 5,
        }
    )
    return features, tracking


def test_tracking_tendencies_are_prior_match_only():
    features, tracking = _tracking_fixture()
    out = build_tracking_features(features, tracking)
    assert set(TRACKING_FEATURE_COLUMNS) <= set(out.columns)
    rows = out.to_dicts()
    # First date: no prior history, zero exposure, uniform-ish priors.
    assert rows[0]["trk_bowler_tracked_balls"] == 0.0
    # Same-date match m2 must not see m1's tracking (shared snapshot).
    assert rows[2]["trk_bowler_tracked_balls"] == 0.0
    assert rows[2]["trk_bowler_line_down_leg"] == rows[0]["trk_bowler_line_down_leg"]
    # Later date sees 4 tracked balls from the first date.
    assert rows[4]["trk_bowler_tracked_balls"] == pytest.approx(np.log1p(4))
    assert rows[4]["trk_bowler_line_down_leg"] > rows[0]["trk_bowler_line_down_leg"]
    # Previous-delivery indicators: second ball sees first ball's line.
    assert rows[0]["trk_prev_available"] == 0.0
    assert rows[1]["trk_prev_available"] == 1.0
    assert rows[1]["trk_prev_line_on_the_stumps"] == 1.0
    assert rows[1]["trk_prev_length_yorker"] == 1.0
    # Current ball never enters its own tendency features: flipping the
    # last match's line does not change its own row.
    flipped = tracking.with_columns(
        pl.when(pl.col("match_id") == "m3")
        .then(pl.lit("wide down leg"))
        .otherwise(pl.col("ball_line"))
        .alias("ball_line")
    )
    out_flipped = build_tracking_features(features, flipped)
    for column in TRACKING_FEATURE_COLUMNS:
        assert out_flipped[column][4] == out[column][4]


def test_audit_tracking_coverage():
    features, tracking = _tracking_fixture()
    audit = audit_tracking(features, tracking)
    assert audit["matches"] == 3
    assert audit["matches_with_tracking_rows"] == 3
    assert audit["field_coverage"]["ball_line"] == 1.0
    assert audit["field_coverage"]["ball_timestamp"] == 0.0
    assert audit["by_season"][0]["season_start_year"] == 2025


def test_gate_verdict_requires_ci_below_zero_and_calibration():
    reference = {"log_loss": 1.5955, "binned_ece": 0.0024}
    passing = gate_verdict(
        {"log_loss": 1.5900, "binned_ece": 0.0030},
        {"ci_95_high": -0.001},
        reference,
    )
    assert passing["enabled"]
    noisy = gate_verdict(
        {"log_loss": 1.5940, "binned_ece": 0.0020},
        {"ci_95_high": 0.001},
        reference,
    )
    assert not noisy["enabled"]
    miscalibrated = gate_verdict(
        {"log_loss": 1.5900, "binned_ece": 0.0100},
        {"ci_95_high": -0.001},
        reference,
    )
    assert not miscalibrated["enabled"]


def test_flag_off_feature_matrix_unchanged():
    # Enrichment columns are appended only when a variant runs; the base
    # model column list must not silently grow.
    from cricket_predictor.models.train import MODEL_FEATURE_COLUMNS

    assert not any(column.startswith(("wx_", "trk_")) for column in MODEL_FEATURE_COLUMNS)
    assert json.dumps(list(MODEL_FEATURE_COLUMNS))  # serialisable, stable
