"""Milestone 6 weather enrichment: historical reanalysis per venue/match.

Sources
-------
Primary (PLAN.md Section 3): Open-Meteo historical archive API (ERA5 /
ERA5-Land), free, no key, CC BY 4.0. Fallback: NASA POWER hourly point API
(MERRA-2 reanalysis), also free and keyless. The fallback exists because
the Open-Meteo free tier enforces a daily request limit per egress IP;
on a shared IP that limit can already be exhausted before we make a
single request (observed 2026-12-26: HTTP 429, ``Retry-After`` ~5.8h,
reset at midnight UTC). Both sources are hourly modelled reanalysis on a
coarse grid (~25 km ERA5, ~50 km MERRA-2), not in-stadium measurements,
and both are fetched into the same canonical hourly table so the feature
derivation and ablation are source-agnostic. The report records which
source actually supplied the ablation data.

Timing honesty
--------------
Cricsheet gives match dates but no start times. IPL matches are mostly
evening starts (~19:30 local) with some afternoon starts (~15:30). To
stay computable before the match in a live setting (where a forecast
would be used), every feature is anchored at or before an assumed
19:30 local start: afternoon/evening-approach means and trends up to
19:00, and precipitation sums over the 6/24/72 hours before 19:30.
No post-start reanalysis actuals are used. The cost is approximation:
for afternoon matches some "pre-start" hours are actually in-match, and
second-innings dew is proxied by the humidity/dew-point-spread trend
into the evening plus an innings interaction, not measured at 22:00.

The 2026 season is sealed: fetch windows and match features are built
only for matches up to the end of 2025 by default.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from cricket_predictor.logs import log_event

logger = logging.getLogger("cricket_predictor.enrichment")

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
NASA_POWER_HOURLY_URL = "https://power.larc.nasa.gov/api/temporal/hourly/point"
SOURCES = ("open-meteo", "nasa-power")

# Canonical hourly columns. Wind gusts exist only in Open-Meteo; the
# feature derivation deliberately uses only variables both sources have.
HOURLY_COLUMNS: tuple[str, ...] = (
    "venue_id",
    "timestamp_utc",
    "temperature_c",
    "relative_humidity_pct",
    "dew_point_c",
    "precipitation_mm",
    "cloud_cover_pct",
    "pressure_hpa",
    "wind_speed_ms",
    "wind_direction_deg",
    "wind_gusts_ms",
)

_OPEN_METEO_HOURLY = (
    "temperature_2m,relative_humidity_2m,dew_point_2m,precipitation,"
    "cloud_cover,surface_pressure,wind_speed_10m,wind_direction_10m,"
    "wind_gusts_10m"
)
_OPEN_METEO_MAP = {
    "temperature_2m": "temperature_c",
    "relative_humidity_2m": "relative_humidity_pct",
    "dew_point_2m": "dew_point_c",
    "precipitation": "precipitation_mm",
    "cloud_cover": "cloud_cover_pct",
    "surface_pressure": "pressure_hpa",
    "wind_speed_10m": "wind_speed_ms",
    "wind_direction_10m": "wind_direction_deg",
    "wind_gusts_10m": "wind_gusts_ms",
}
_NASA_POWER_PARAMETERS = "T2M,RH2M,T2MDEW,PRECTOTCORR,CLOUD_AMT,PS,WS10M,WD10M"
_NASA_POWER_MAP = {
    "T2M": "temperature_c",
    "RH2M": "relative_humidity_pct",
    "T2MDEW": "dew_point_c",
    "PRECTOTCORR": "precipitation_mm",
    "CLOUD_AMT": "cloud_cover_pct",
    "PS": "pressure_hpa",  # kPa in the API; converted to hPa on parse
    "WS10M": "wind_speed_ms",
    "WD10M": "wind_direction_deg",
}
_NASA_FILL = -999.0

# Assumed local start anchor; see module docstring.
ANCHOR_HOUR = 19
ANCHOR_MINUTE = 30

MATCH_WEATHER_COLUMNS: tuple[str, ...] = (
    "wx_available",
    "wx_temp_afternoon_c",
    "wx_temp_evening_c",
    "wx_temp_day_max_c",
    "wx_humidity_afternoon_pct",
    "wx_humidity_evening_pct",
    "wx_humidity_rise_pct",
    "wx_dew_point_evening_c",
    "wx_dew_spread_evening_c",
    "wx_dew_spread_trend_c",
    "wx_precip_prev_6h_mm",
    "wx_precip_prev_24h_mm",
    "wx_precip_prev_72h_mm",
    "wx_cloud_evening_pct",
    "wx_pressure_evening_hpa",
    "wx_wind_speed_evening_ms",
    "wx_wind_dir_sin",
    "wx_wind_dir_cos",
)

# Per-delivery columns: match weather plus second-innings interactions
# (dew is primarily a chase phenomenon).
WEATHER_FEATURE_COLUMNS: tuple[str, ...] = MATCH_WEATHER_COLUMNS + (
    "wx_humidity_x_innings2",
    "wx_dew_spread_x_innings2",
)


class WeatherRateLimitError(RuntimeError):
    """Raised when a weather API asks us to back off for a long time.

    Fetching stops rather than hammering the API; already-cached windows
    remain usable and the fetch can be resumed later.
    """

    def __init__(self, source: str, retry_after_seconds: float | None) -> None:
        self.source = source
        self.retry_after_seconds = retry_after_seconds
        super().__init__(
            f"{source} rate limit hit (Retry-After: {retry_after_seconds}s); "
            "stopping fetch. Cached windows are kept; rerun later to resume, "
            "or use --source nasa-power."
        )


def load_venue_reference(path: str | Path = "data/reference/venues.csv") -> pl.DataFrame:
    """Load and validate the committed venue coordinate reference."""
    venues = pl.read_csv(path)
    required = {"venue_id", "venue_name", "city", "latitude", "longitude", "timezone"}
    missing = required - set(venues.columns)
    if missing:
        raise ValueError(f"Venue reference missing columns: {sorted(missing)}")
    if venues["venue_id"].n_unique() != venues.height:
        raise ValueError("Venue reference has duplicate venue_id values")
    for row in venues.iter_rows(named=True):
        if not (-90.0 <= row["latitude"] <= 90.0 and -180.0 <= row["longitude"] <= 180.0):
            raise ValueError(f"Invalid coordinates for venue {row['venue_id']}")
        ZoneInfo(row["timezone"])  # raises on an unknown timezone
    return venues


def fetch_windows(
    matches: pl.DataFrame,
    max_match_date: date = date(2025, 12, 31),
    merge_gap_days: int = 21,
    pad_before_days: int = 4,
    pad_after_days: int = 1,
) -> list[dict]:
    """Contiguous per-venue date windows covering matches up to a cutoff.

    Windows are padded before each match (for 72h precipitation) and
    merged across small gaps so we make ~10^2 requests, not one per
    match. Matches after ``max_match_date`` (the sealed 2026 season by
    default) never generate windows.
    """
    eligible = matches.filter(pl.col("match_date") <= max_match_date)
    windows: list[dict] = []
    for (venue_id,), group in eligible.group_by(["venue_id"], maintain_order=True):
        dates = sorted(group["match_date"].to_list())
        start = dates[0] - timedelta(days=pad_before_days)
        end = dates[0] + timedelta(days=pad_after_days)
        for match_date in dates[1:]:
            window_start = match_date - timedelta(days=pad_before_days)
            window_end = match_date + timedelta(days=pad_after_days)
            if (window_start - end).days <= merge_gap_days:
                end = max(end, window_end)
            else:
                windows.append({"venue_id": venue_id, "start": start, "end": end})
                start, end = window_start, window_end
        windows.append({"venue_id": venue_id, "start": start, "end": end})
    return sorted(windows, key=lambda w: (w["venue_id"], w["start"]))


def _request_url(source: str, venue: dict, start: date, end: date) -> str:
    if source == "open-meteo":
        params = {
            "latitude": venue["latitude"],
            "longitude": venue["longitude"],
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "hourly": _OPEN_METEO_HOURLY,
            "wind_speed_unit": "ms",
            "timezone": venue["timezone"],
        }
        return f"{OPEN_METEO_ARCHIVE_URL}?{urllib.parse.urlencode(params)}"
    if source == "nasa-power":
        params = {
            "parameters": _NASA_POWER_PARAMETERS,
            "community": "RE",
            "longitude": venue["longitude"],
            "latitude": venue["latitude"],
            "start": start.strftime("%Y%m%d"),
            "end": end.strftime("%Y%m%d"),
            "format": "JSON",
            "time-standard": "UTC",
        }
        return f"{NASA_POWER_HOURLY_URL}?{urllib.parse.urlencode(params)}"
    raise ValueError(f"Unknown weather source: {source!r} (expected one of {SOURCES})")


def _http_get_json(
    url: str,
    source: str,
    opener: Callable[..., object] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    max_retries: int = 3,
    timeout: float = 120,
) -> dict:
    """GET JSON with bounded retry/backoff; long 429s stop the fetch."""
    open_url = opener or urllib.request.urlopen

    def retrying(attempt: int, error: Exception, wait_seconds: float) -> None:
        log_event(
            logger,
            logging.WARNING,
            "weather.retry",
            "weather request failed; retrying",
            source=source,
            attempt=attempt + 1,
            wait_seconds=wait_seconds,
            error=str(error),
        )

    for attempt in range(max_retries + 1):
        request = urllib.request.Request(
            url, headers={"User-Agent": "cricket-predictor/0.1 (research; weather ablation)"}
        )
        try:
            with open_url(request, timeout=timeout) as response:  # noqa: S310 - fixed API hosts
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            if error.code == 429:
                retry_after = error.headers.get("Retry-After") if error.headers else None
                retry_seconds = float(retry_after) if retry_after else None
                if retry_seconds is None or retry_seconds > 60:
                    raise WeatherRateLimitError(source, retry_seconds) from error
                retrying(attempt, error, retry_seconds)
                sleep(retry_seconds)
                continue
            if error.code >= 500 and attempt < max_retries:
                retrying(attempt, error, 2.0**attempt)
                sleep(2.0**attempt)
                continue
            raise
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt < max_retries:
                retrying(attempt, error, 2.0**attempt)
                sleep(2.0**attempt)
                continue
            raise
    raise RuntimeError(f"Weather fetch failed after {max_retries} retries: {url}")


def parse_open_meteo(payload: dict, venue: dict) -> pl.DataFrame:
    """Canonical hourly rows from an Open-Meteo archive response.

    Open-Meteo returns local wall-clock timestamps in the requested
    timezone; they are converted to UTC here.
    """
    hourly = payload.get("hourly") or {}
    times = hourly.get("time") or []
    timezone = ZoneInfo(venue["timezone"])
    rows: dict[str, list] = {column: [] for column in HOURLY_COLUMNS}
    for i, stamp in enumerate(times):
        local = datetime.fromisoformat(stamp).replace(tzinfo=timezone)
        rows["venue_id"].append(venue["venue_id"])
        rows["timestamp_utc"].append(local.astimezone(UTC).replace(tzinfo=None))
        for api_name, column in _OPEN_METEO_MAP.items():
            values = hourly.get(api_name) or []
            rows[column].append(values[i] if i < len(values) else None)
    return pl.DataFrame(rows, schema=_hourly_schema())


def parse_nasa_power(payload: dict, venue: dict) -> pl.DataFrame:
    """Canonical hourly rows from a NASA POWER hourly response (UTC)."""
    parameters = (payload.get("properties") or {}).get("parameter") or {}
    stamps = sorted({stamp for series in parameters.values() for stamp in series})
    rows: dict[str, list] = {column: [] for column in HOURLY_COLUMNS}
    for stamp in stamps:
        rows["venue_id"].append(venue["venue_id"])
        rows["timestamp_utc"].append(datetime.strptime(stamp, "%Y%m%d%H"))
        for api_name, column in _NASA_POWER_MAP.items():
            value = (parameters.get(api_name) or {}).get(stamp)
            if value is None or value <= _NASA_FILL + 1:
                rows[column].append(None)
            elif column == "pressure_hpa":
                rows[column].append(float(value) * 10.0)  # kPa -> hPa
            else:
                rows[column].append(float(value))
        rows["wind_gusts_ms"].append(None)
    return pl.DataFrame(rows, schema=_hourly_schema())


def _hourly_schema() -> dict:
    schema = {column: pl.Float64 for column in HOURLY_COLUMNS}
    schema["venue_id"] = pl.String
    schema["timestamp_utc"] = pl.Datetime("us")
    return schema


_PARSERS = {"open-meteo": parse_open_meteo, "nasa-power": parse_nasa_power}


def fetch_weather(
    matches: pl.DataFrame,
    venues: pl.DataFrame,
    cache_dir: str | Path = "data/raw/weather",
    source: str = "open-meteo",
    max_match_date: date = date(2025, 12, 31),
    pad_after_days: int = 1,
    opener: Callable[..., object] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    request_delay_seconds: float = 0.25,
) -> dict:
    """Fetch (or reuse cached) hourly weather for all match windows.

    Raw JSON responses are cached under ``cache_dir/<source>/`` with a
    manifest recording URL parameters, fetch time and SHA-256. Nothing
    under the cache is committed. Returns a summary dict; the canonical
    hourly table is written to ``cache_dir/hourly_<source>.parquet``.
    """
    if source not in SOURCES:
        raise ValueError(f"Unknown weather source: {source!r} (expected one of {SOURCES})")
    cache = Path(cache_dir) / source
    cache.mkdir(parents=True, exist_ok=True)
    venue_by_id = {row["venue_id"]: row for row in venues.iter_rows(named=True)}
    windows = fetch_windows(matches, max_match_date=max_match_date, pad_after_days=pad_after_days)
    manifest_path = cache / "manifest.json"
    manifest: list[dict] = []
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
    manifest_keys = {(e["venue_id"], e["start"], e["end"]) for e in manifest}

    frames: list[pl.DataFrame] = []
    fetched = 0
    cached = 0
    started = time.monotonic()
    for window in windows:
        venue = venue_by_id.get(window["venue_id"])
        if venue is None:
            raise ValueError(f"Match venue {window['venue_id']} missing from venue reference")
        name = f"{window['venue_id']}_{window['start']}_{window['end']}.json"
        path = cache / name
        if path.is_file():
            payload = json.loads(path.read_text())
            cached += 1
        else:
            url = _request_url(source, venue, window["start"], window["end"])
            payload = _http_get_json(url, source, opener=opener, sleep=sleep)
            raw = json.dumps(payload).encode("utf-8")
            path.write_bytes(raw)
            fetched += 1
            key = (window["venue_id"], window["start"].isoformat(), window["end"].isoformat())
            if key not in manifest_keys:
                manifest.append(
                    {
                        "venue_id": window["venue_id"],
                        "start": window["start"].isoformat(),
                        "end": window["end"].isoformat(),
                        "url": url,
                        "fetched_at_utc": datetime.now(UTC).isoformat(),
                        "sha256": hashlib.sha256(raw).hexdigest(),
                        "bytes": len(raw),
                    }
                )
                manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
            if request_delay_seconds > 0:
                sleep(request_delay_seconds)
        frames.append(_PARSERS[source](payload, venue))

    hourly = (
        pl.concat(frames).unique(subset=["venue_id", "timestamp_utc"], keep="first")
        if frames
        else pl.DataFrame(schema=_hourly_schema())
    ).sort(["venue_id", "timestamp_utc"])
    output_path = Path(cache_dir) / f"hourly_{source}.parquet"
    hourly.write_parquet(output_path)
    return {
        "source": source,
        "windows": len(windows),
        "fetched": fetched,
        "cached": cached,
        "hourly_rows": hourly.height,
        "venues": hourly["venue_id"].n_unique() if hourly.height else 0,
        "hourly_path": str(output_path),
        "runtime_seconds": time.monotonic() - started,
    }


def _window_mean(
    hours: np.ndarray, values: np.ndarray, start_hour: int, end_hour: int
) -> float | None:
    mask = (hours >= start_hour) & (hours < end_hour) & ~np.isnan(values)
    return float(values[mask].mean()) if mask.any() else None


def build_match_weather(
    matches: pl.DataFrame,
    hourly: pl.DataFrame,
    venues: pl.DataFrame,
    max_match_date: date = date(2025, 12, 31),
) -> pl.DataFrame:
    """One weather feature row per match (up to the 2025 cutoff).

    All aggregates use local hours at or before the assumed 19:30 start
    anchor; precipitation sums cover the hours before the anchor.
    Matches with no hourly coverage get ``wx_available = 0`` and nulls
    (the model encoder imputes train medians).
    """
    venue_by_id = {row["venue_id"]: row for row in venues.iter_rows(named=True)}
    hourly_by_venue: dict[str, tuple[np.ndarray, dict[str, np.ndarray]]] = {}
    for (venue_id,), group in hourly.group_by(["venue_id"], maintain_order=True):
        group = group.sort("timestamp_utc")
        stamps = group["timestamp_utc"].to_numpy().astype("datetime64[us]")
        columns = {
            column: group[column].to_numpy().astype(np.float64) for column in HOURLY_COLUMNS[2:]
        }
        hourly_by_venue[venue_id] = (stamps, columns)

    eligible = matches.filter(pl.col("match_date") <= max_match_date).sort(
        ["match_date", "match_id"]
    )
    rows: list[dict] = []
    for match in eligible.iter_rows(named=True):
        row: dict = {"match_id": match["match_id"], "venue_id": match["venue_id"]}
        for column in MATCH_WEATHER_COLUMNS:
            row[column] = None
        row["wx_available"] = 0.0
        venue = venue_by_id.get(match["venue_id"])
        entry = hourly_by_venue.get(match["venue_id"])
        if venue is not None and entry is not None:
            stamps, columns = entry
            timezone = ZoneInfo(venue["timezone"])
            anchor_local = datetime(
                match["match_date"].year,
                match["match_date"].month,
                match["match_date"].day,
                ANCHOR_HOUR,
                ANCHOR_MINUTE,
                tzinfo=timezone,
            )
            anchor_utc = anchor_local.astimezone(UTC).replace(tzinfo=None)
            anchor_np = np.datetime64(anchor_utc, "us")
            # Local calendar day of the match, as UTC bounds.
            day_start_local = anchor_local.replace(hour=0, minute=0)
            day_start_utc = np.datetime64(
                day_start_local.astimezone(UTC).replace(tzinfo=None), "us"
            )
            day_mask = (stamps >= day_start_utc) & (stamps < anchor_np)
            if day_mask.any():
                local_hours = (
                    (stamps[day_mask] - day_start_utc).astype("timedelta64[h]").astype(int)
                )
                temp = columns["temperature_c"][day_mask]
                humidity = columns["relative_humidity_pct"][day_mask]
                dew = columns["dew_point_c"][day_mask]
                spread = temp - dew
                wind_dir = np.deg2rad(columns["wind_direction_deg"][day_mask])
                evening = (local_hours >= 17) & (local_hours < 20)
                row.update(
                    {
                        "wx_available": 1.0,
                        "wx_temp_afternoon_c": _window_mean(local_hours, temp, 14, 17),
                        "wx_temp_evening_c": _window_mean(local_hours, temp, 17, 20),
                        "wx_temp_day_max_c": (
                            float(np.nanmax(temp)) if not np.all(np.isnan(temp)) else None
                        ),
                        "wx_humidity_afternoon_pct": _window_mean(local_hours, humidity, 14, 17),
                        "wx_humidity_evening_pct": _window_mean(local_hours, humidity, 17, 20),
                        "wx_dew_point_evening_c": _window_mean(local_hours, dew, 17, 20),
                        "wx_dew_spread_evening_c": _window_mean(local_hours, spread, 17, 20),
                        "wx_cloud_evening_pct": _window_mean(
                            local_hours, columns["cloud_cover_pct"][day_mask], 17, 20
                        ),
                        "wx_pressure_evening_hpa": _window_mean(
                            local_hours, columns["pressure_hpa"][day_mask], 17, 20
                        ),
                        "wx_wind_speed_evening_ms": _window_mean(
                            local_hours, columns["wind_speed_ms"][day_mask], 17, 20
                        ),
                    }
                )
                if row["wx_humidity_evening_pct"] is not None and (
                    row["wx_humidity_afternoon_pct"] is not None
                ):
                    row["wx_humidity_rise_pct"] = (
                        row["wx_humidity_evening_pct"] - row["wx_humidity_afternoon_pct"]
                    )
                afternoon_spread = _window_mean(local_hours, spread, 14, 17)
                if row["wx_dew_spread_evening_c"] is not None and afternoon_spread is not None:
                    row["wx_dew_spread_trend_c"] = row["wx_dew_spread_evening_c"] - afternoon_spread
                if evening.any() and not np.all(np.isnan(wind_dir[evening])):
                    row["wx_wind_dir_sin"] = float(np.nanmean(np.sin(wind_dir[evening])))
                    row["wx_wind_dir_cos"] = float(np.nanmean(np.cos(wind_dir[evening])))
                precip = columns["precipitation_mm"]
                for label, hours_back in (("6h", 6), ("24h", 24), ("72h", 72)):
                    start_np = anchor_np - np.timedelta64(hours_back, "h")
                    mask = (stamps >= start_np) & (stamps < anchor_np)
                    values = precip[mask]
                    row[f"wx_precip_prev_{label}_mm"] = (
                        float(np.nansum(values)) if mask.any() else None
                    )
        rows.append(row)

    schema = {"match_id": pl.String, "venue_id": pl.String}
    schema.update({column: pl.Float64 for column in MATCH_WEATHER_COLUMNS})
    return pl.DataFrame(rows, schema=schema)


def attach_weather_features(features: pl.DataFrame, match_weather: pl.DataFrame) -> pl.DataFrame:
    """Join match weather onto delivery feature rows + innings interactions.

    Rows whose match has no weather row (e.g. sealed 2026 rows if a
    caller passes them) get null weather features and ``wx_available``
    0; training code filters those seasons out before this point.
    """
    joined = features.join(match_weather.drop("venue_id"), on="match_id", how="left").with_columns(
        pl.col("wx_available").fill_null(0.0)
    )
    second = (pl.col("innings_number") >= 2).cast(pl.Float64)
    return joined.with_columns(
        (pl.col("wx_humidity_evening_pct") * second).alias("wx_humidity_x_innings2"),
        (pl.col("wx_dew_spread_evening_c") * second).alias("wx_dew_spread_x_innings2"),
    )


def weather_coverage(match_weather: pl.DataFrame) -> dict:
    """Coverage summary for the report."""
    available = match_weather.filter(pl.col("wx_available") > 0)
    return {
        "matches": match_weather.height,
        "matches_with_weather": available.height,
        "coverage": (available.height / match_weather.height if match_weather.height else math.nan),
        "venues_with_weather": available["venue_id"].n_unique(),
    }


# ---------------------------------------------------------------------------
# Milestone 13: men's Test/first-class weather features.
#
# Per-day morning conditions, anchored at an assumed 10:30 local start:
# every aggregate uses hours at or before 10:00 local on the match day in
# question, so nothing from after play starts that day can leak. The day
# index for a delivery is the balls-bowled proxy from the feature
# builder (540 legal balls per scheduled day), documented as an
# approximation: rain-shortened days shift later deliveries to an
# earlier proxy day, which biases toward the null rather than leaking.
# Match-level aggregates available at the toss (day-1 morning + prior
# precipitation) are included alongside the per-day values.
# ---------------------------------------------------------------------------

TEST_WEATHER_FEATURE_COLUMNS: tuple[str, ...] = (
    "wx_available",
    "wx_day_temp_morning_c",
    "wx_day_humidity_morning_pct",
    "wx_day_dew_spread_morning_c",
    "wx_day_cloud_morning_pct",
    "wx_day_pressure_morning_hpa",
    "wx_day_wind_speed_morning_ms",
    "wx_day_precip_prev_6h_mm",
    "wx_day_precip_prev_24h_mm",
    "wx_match_precip_prev_72h_mm",
    "wx_day_humidity_x_new_ball",
    "wx_day_cloud_x_new_ball",
    "wx_day_dew_spread_x_new_ball",
)

TEST_ANCHOR_HOUR = 10
TEST_ANCHOR_MINUTE = 30


def build_test_day_weather(
    matches: pl.DataFrame,
    hourly: pl.DataFrame,
    venues: pl.DataFrame,
    max_match_date: date = date(2025, 12, 31),
    max_days: int = 6,
) -> pl.DataFrame:
    """One morning-weather row per (match, day_index 1..max_days).

    Aggregates use local hours 06:00-10:00 on that calendar day
    (match_date + day_index - 1) and precipitation sums over the 6/24
    hours before the 10:30 anchor; the 72h match-level sum is anchored
    at day 1. Matches/days with no hourly coverage get
    ``wx_available = 0`` and nulls (encoder imputes train medians).
    """
    venue_by_id = {row["venue_id"]: row for row in venues.iter_rows(named=True)}
    hourly_by_venue: dict[str, tuple[np.ndarray, dict[str, np.ndarray]]] = {}
    for (venue_id,), group in hourly.group_by(["venue_id"], maintain_order=True):
        group = group.sort("timestamp_utc")
        stamps = group["timestamp_utc"].to_numpy().astype("datetime64[us]")
        columns = {
            column: group[column].to_numpy().astype(np.float64) for column in HOURLY_COLUMNS[2:]
        }
        hourly_by_venue[venue_id] = (stamps, columns)

    eligible = matches.filter(pl.col("match_date") <= max_match_date).sort(
        ["match_date", "match_id"]
    )
    rows: list[dict] = []
    for match in eligible.iter_rows(named=True):
        venue = venue_by_id.get(match["venue_id"])
        entry = hourly_by_venue.get(match["venue_id"])
        for day_index in range(1, max_days + 1):
            row: dict = {
                "match_id": match["match_id"],
                "venue_id": match["venue_id"],
                "day_index": day_index,
            }
            for column in TEST_WEATHER_FEATURE_COLUMNS:
                row[column] = None
            row["wx_available"] = 0.0
            if venue is not None and entry is not None:
                stamps, columns = entry
                timezone = ZoneInfo(venue["timezone"])
                day_date = match["match_date"] + timedelta(days=day_index - 1)
                anchor_local = datetime(
                    day_date.year,
                    day_date.month,
                    day_date.day,
                    TEST_ANCHOR_HOUR,
                    TEST_ANCHOR_MINUTE,
                    tzinfo=timezone,
                )
                anchor_utc = anchor_local.astimezone(UTC).replace(tzinfo=None)
                anchor_np = np.datetime64(anchor_utc, "us")
                day_start_local = anchor_local.replace(hour=0, minute=0)
                day_start_utc = np.datetime64(
                    day_start_local.astimezone(UTC).replace(tzinfo=None), "us"
                )
                day_mask = (stamps >= day_start_utc) & (stamps < anchor_np)
                if day_mask.any():
                    local_hours = (
                        (stamps[day_mask] - day_start_utc).astype("timedelta64[h]").astype(int)
                    )
                    temp = columns["temperature_c"][day_mask]
                    humidity = columns["relative_humidity_pct"][day_mask]
                    dew = columns["dew_point_c"][day_mask]
                    spread = temp - dew
                    row.update(
                        {
                            "wx_available": 1.0,
                            "wx_day_temp_morning_c": _window_mean(local_hours, temp, 6, 10),
                            "wx_day_humidity_morning_pct": _window_mean(
                                local_hours, humidity, 6, 10
                            ),
                            "wx_day_dew_spread_morning_c": _window_mean(local_hours, spread, 6, 10),
                            "wx_day_cloud_morning_pct": _window_mean(
                                local_hours, columns["cloud_cover_pct"][day_mask], 6, 10
                            ),
                            "wx_day_pressure_morning_hpa": _window_mean(
                                local_hours, columns["pressure_hpa"][day_mask], 6, 10
                            ),
                            "wx_day_wind_speed_morning_ms": _window_mean(
                                local_hours, columns["wind_speed_ms"][day_mask], 6, 10
                            ),
                        }
                    )
                    precip = columns["precipitation_mm"]
                    for label, hours_back in (("6h", 6), ("24h", 24)):
                        start_np = anchor_np - np.timedelta64(hours_back, "h")
                        mask = (stamps >= start_np) & (stamps < anchor_np)
                        values = precip[mask]
                        row[f"wx_day_precip_prev_{label}_mm"] = (
                            float(np.nansum(values)) if mask.any() else None
                        )
                    if day_index == 1:
                        start_np = anchor_np - np.timedelta64(72, "h")
                        mask = (stamps >= start_np) & (stamps < anchor_np)
                        values = precip[mask]
                        row["wx_match_precip_prev_72h_mm"] = (
                            float(np.nansum(values)) if mask.any() else None
                        )
            rows.append(row)
    # Match-level 72h precipitation is a toss-time quantity: broadcast
    # the day-1 value to every day row of the match.
    frame = pl.DataFrame(rows)
    match_precip = frame.filter(pl.col("day_index") == 1).select(
        "match_id", pl.col("wx_match_precip_prev_72h_mm").alias("_match_precip_72h")
    )
    frame = (
        frame.drop("wx_match_precip_prev_72h_mm")
        .join(match_precip, on="match_id", how="left")
        .rename({"_match_precip_72h": "wx_match_precip_prev_72h_mm"})
    )
    schema = {"match_id": pl.String, "venue_id": pl.String, "day_index": pl.Int64}
    schema.update({column: pl.Float64 for column in TEST_WEATHER_FEATURE_COLUMNS})
    return frame.select([*schema]).cast(schema)  # type: ignore[arg-type]


def attach_test_weather_features(
    features: pl.DataFrame | pl.LazyFrame, day_weather: pl.DataFrame
) -> pl.DataFrame | pl.LazyFrame:
    """Join per-day weather onto Test feature rows by day proxy.

    ``test_day_proxy`` (1..scheduled days) selects the morning row;
    new-ball interactions use the phase label. Rows with no weather
    (sealed 2026, unknown venue) get nulls and ``wx_available`` 0.
    """
    right = day_weather.drop("venue_id")
    if isinstance(features, pl.LazyFrame):
        right = right.lazy()
    joined = features.join(
        right,
        left_on=["match_id", "test_day_proxy"],
        right_on=["match_id", "day_index"],
        how="left",
    ).with_columns(pl.col("wx_available").fill_null(0.0))
    new_ball = (pl.col("phase") == "new_ball").cast(pl.Float64)
    return joined.with_columns(
        (pl.col("wx_day_humidity_morning_pct") * new_ball).alias("wx_day_humidity_x_new_ball"),
        (pl.col("wx_day_cloud_morning_pct") * new_ball).alias("wx_day_cloud_x_new_ball"),
        (pl.col("wx_day_dew_spread_morning_c") * new_ball).alias("wx_day_dew_spread_x_new_ball"),
    )


# ---------------------------------------------------------------------------
# Milestone 14: men's ODI/List A weather features (production).
#
# Exact feature spec of the predeclared ODI weather ablation
# (artifacts/odi-weather-ablation/PROTOCOL.md, gate passed 2026-12-29:
# 2025 log loss 1.3023 -> 1.3013, match-bootstrap CI [-0.0014, -0.0005]).
# Assumed 11:00 local start anchor; early (04:00-07:00) and morning
# (07:00-11:00) means, humidity rise / dew-spread trend, precipitation
# sums over the 6/24/72 hours before the anchor, morning wind-direction
# sin/cos, plus second-innings interactions of morning humidity and dew
# spread. No post-anchor hours are used, so in live serving these come
# from morning observations / short-lead forecast (see the forecast
# provider below). ``wx_available`` is shared with the Test weather spec;
# every other column name is disjoint, and the serving assembler resolves
# ``wx_available`` by match format.
# ---------------------------------------------------------------------------

ODI_ANCHOR_HOUR = 11

ODI_MATCH_WEATHER_COLUMNS: tuple[str, ...] = (
    "wx_available",
    "wx_temp_early_c",
    "wx_temp_morning_c",
    "wx_temp_morning_max_c",
    "wx_humidity_early_pct",
    "wx_humidity_morning_pct",
    "wx_humidity_rise_pct",
    "wx_dew_point_morning_c",
    "wx_dew_spread_morning_c",
    "wx_dew_spread_trend_c",
    "wx_precip_prev_6h_mm",
    "wx_precip_prev_24h_mm",
    "wx_precip_prev_72h_mm",
    "wx_cloud_morning_pct",
    "wx_pressure_morning_hpa",
    "wx_wind_speed_morning_ms",
    "wx_wind_dir_sin",
    "wx_wind_dir_cos",
)

# Per-delivery columns: match weather plus second-innings interactions
# (dew under lights is primarily a chase phenomenon).
ODI_WEATHER_FEATURE_COLUMNS: tuple[str, ...] = ODI_MATCH_WEATHER_COLUMNS + (
    "wx_humidity_x_innings2",
    "wx_dew_spread_x_innings2",
)


def build_odi_match_weather(
    matches: pl.DataFrame,
    hourly: pl.DataFrame,
    venues: pl.DataFrame,
    max_match_date: date = date(2025, 12, 31),
) -> pl.DataFrame:
    """One ODI weather feature row per match (up to the 2025 cutoff).

    All aggregates use local hours before the assumed 11:00 start anchor
    (early 04:00-07:00, morning 07:00-11:00); precipitation sums cover
    the 6/24/72 hours before the anchor. Matches with no hourly coverage
    (or an unknown venue) get ``wx_available = 0`` and nulls; the model
    encoder imputes train medians, exactly the training-time missing
    path live serving falls back to.
    """
    venue_by_id = {row["venue_id"]: row for row in venues.iter_rows(named=True)}
    hourly_by_venue: dict[str, tuple[np.ndarray, dict[str, np.ndarray]]] = {}
    for (venue_id,), group in hourly.group_by(["venue_id"], maintain_order=True):
        group = group.sort("timestamp_utc")
        stamps = group["timestamp_utc"].to_numpy().astype("datetime64[us]")
        columns = {
            column: group[column].to_numpy().astype(np.float64) for column in HOURLY_COLUMNS[2:]
        }
        hourly_by_venue[venue_id] = (stamps, columns)

    eligible = matches.filter(pl.col("match_date") <= max_match_date).sort(
        ["match_date", "match_id"]
    )
    rows: list[dict] = []
    for match in eligible.iter_rows(named=True):
        row: dict = {"match_id": match["match_id"], "venue_id": match["venue_id"]}
        for column in ODI_MATCH_WEATHER_COLUMNS:
            row[column] = None
        row["wx_available"] = 0.0
        venue = venue_by_id.get(match["venue_id"])
        entry = hourly_by_venue.get(match["venue_id"])
        if venue is not None and entry is not None:
            stamps, columns = entry
            timezone = ZoneInfo(venue["timezone"])
            anchor_local = datetime(
                match["match_date"].year,
                match["match_date"].month,
                match["match_date"].day,
                ODI_ANCHOR_HOUR,
                0,
                tzinfo=timezone,
            )
            anchor_np = np.datetime64(anchor_local.astimezone(UTC).replace(tzinfo=None), "us")
            day_start_utc = np.datetime64(
                anchor_local.replace(hour=0, minute=0).astimezone(UTC).replace(tzinfo=None),
                "us",
            )
            day_mask = (stamps >= day_start_utc) & (stamps < anchor_np)
            if day_mask.any():
                local_hours = (
                    (stamps[day_mask] - day_start_utc).astype("timedelta64[h]").astype(int)
                )
                temp = columns["temperature_c"][day_mask]
                humidity = columns["relative_humidity_pct"][day_mask]
                dew = columns["dew_point_c"][day_mask]
                spread = temp - dew
                wind_dir = np.deg2rad(columns["wind_direction_deg"][day_mask])
                morning = (local_hours >= 7) & (local_hours < 11)
                row.update(
                    {
                        "wx_available": 1.0,
                        "wx_temp_early_c": _window_mean(local_hours, temp, 4, 7),
                        "wx_temp_morning_c": _window_mean(local_hours, temp, 7, 11),
                        # Max over the pre-anchor local day, as in the
                        # ablation definition (name kept for parity).
                        "wx_temp_morning_max_c": (
                            float(np.nanmax(temp)) if not np.all(np.isnan(temp)) else None
                        ),
                        "wx_humidity_early_pct": _window_mean(local_hours, humidity, 4, 7),
                        "wx_humidity_morning_pct": _window_mean(local_hours, humidity, 7, 11),
                        "wx_dew_point_morning_c": _window_mean(local_hours, dew, 7, 11),
                        "wx_dew_spread_morning_c": _window_mean(local_hours, spread, 7, 11),
                        "wx_cloud_morning_pct": _window_mean(
                            local_hours, columns["cloud_cover_pct"][day_mask], 7, 11
                        ),
                        "wx_pressure_morning_hpa": _window_mean(
                            local_hours, columns["pressure_hpa"][day_mask], 7, 11
                        ),
                        "wx_wind_speed_morning_ms": _window_mean(
                            local_hours, columns["wind_speed_ms"][day_mask], 7, 11
                        ),
                    }
                )
                if row["wx_humidity_morning_pct"] is not None and (
                    row["wx_humidity_early_pct"] is not None
                ):
                    row["wx_humidity_rise_pct"] = (
                        row["wx_humidity_morning_pct"] - row["wx_humidity_early_pct"]
                    )
                early_spread = _window_mean(local_hours, spread, 4, 7)
                if row["wx_dew_spread_morning_c"] is not None and early_spread is not None:
                    row["wx_dew_spread_trend_c"] = row["wx_dew_spread_morning_c"] - early_spread
                if morning.any() and not np.all(np.isnan(wind_dir[morning])):
                    row["wx_wind_dir_sin"] = float(np.nanmean(np.sin(wind_dir[morning])))
                    row["wx_wind_dir_cos"] = float(np.nanmean(np.cos(wind_dir[morning])))
                precip = columns["precipitation_mm"]
                for label, hours_back in (("6h", 6), ("24h", 24), ("72h", 72)):
                    start_np = anchor_np - np.timedelta64(hours_back, "h")
                    mask = (stamps >= start_np) & (stamps < anchor_np)
                    values = precip[mask]
                    row[f"wx_precip_prev_{label}_mm"] = (
                        float(np.nansum(values)) if mask.any() else None
                    )
        rows.append(row)

    schema = {"match_id": pl.String, "venue_id": pl.String}
    schema.update({column: pl.Float64 for column in ODI_MATCH_WEATHER_COLUMNS})
    return pl.DataFrame(rows, schema=schema)


def attach_odi_weather_features(
    features: pl.DataFrame | pl.LazyFrame, match_weather: pl.DataFrame
) -> pl.DataFrame | pl.LazyFrame:
    """Join ODI match weather onto delivery rows + innings interactions.

    Rows whose match has no weather row (e.g. sealed 2026 rows if a
    caller passes them) get null weather features and ``wx_available``
    0; training code filters those seasons out before this point.
    """
    right = match_weather.drop("venue_id") if "venue_id" in match_weather.columns else match_weather
    if isinstance(features, pl.LazyFrame):
        right = right.lazy()
    joined = features.join(right, on="match_id", how="left").with_columns(
        pl.col("wx_available").fill_null(0.0)
    )
    second = (pl.col("innings_number") >= 2).cast(pl.Float64)
    return joined.with_columns(
        (pl.col("wx_humidity_morning_pct") * second).alias("wx_humidity_x_innings2"),
        (pl.col("wx_dew_spread_morning_c") * second).alias("wx_dew_spread_x_innings2"),
    )


def odi_weather_enabled() -> bool:
    """Kill switch: ``CRICKET_ODI_WEATHER=0`` disables live forecast fetch."""
    return os.environ.get("CRICKET_ODI_WEATHER", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def odi_forecast_url(venue: dict) -> str:
    """Open-Meteo forecast URL for one venue (CC BY 4.0, keyless).

    ``past_days=5`` covers the 72h precipitation window even when the
    match started yesterday local; ``forecast_days=2`` covers a match
    whose local date is tomorrow UTC-side. Only hours at/before the
    11:00 local anchor enter the features (builder construction), so
    post-anchor forecast hours are fetched but discarded.
    """
    params = {
        "latitude": venue["latitude"],
        "longitude": venue["longitude"],
        "hourly": _OPEN_METEO_HOURLY,
        "wind_speed_unit": "ms",
        "timezone": venue["timezone"],
        "past_days": 5,
        "forecast_days": 2,
    }
    return f"{OPEN_METEO_FORECAST_URL}?{urllib.parse.urlencode(params)}"


def fetch_odi_forecast_weather(
    venue: dict,
    match_date: date,
    *,
    opener: Callable[..., object] | None = None,
    timeout: float = 3.0,
) -> dict[str, float] | None:
    """Morning weather features for a live ODI, or None on any failure.

    3s timeout, no retries in the request path: any error, rate limit,
    malformed payload or missing coverage returns None and serving
    falls back to ``wx_available=0`` + train-median imputation (the
    exact training-time missing path). Never raises.
    """
    try:
        payload = _http_get_json(
            odi_forecast_url(venue),
            "open-meteo-forecast",
            opener=opener,
            max_retries=0,
            timeout=timeout,
        )
        hourly = parse_open_meteo(payload, venue)
        matches = pl.DataFrame(
            {
                "match_id": ["live"],
                "venue_id": [venue["venue_id"]],
                "match_date": [match_date],
            }
        )
        venues = pl.DataFrame(
            {
                "venue_id": [venue["venue_id"]],
                "venue_name": [venue.get("venue_name") or venue.get("name") or ""],
                "city": [venue.get("city") or ""],
                "latitude": [float(venue["latitude"])],
                "longitude": [float(venue["longitude"])],
                "timezone": [venue["timezone"]],
            }
        )
        # Live serving is not the sealed training set: the anchor date
        # is the match's venue-local date, passed explicitly.
        built = build_odi_match_weather(matches, hourly, venues, max_match_date=match_date)
        if built.height != 1 or float(built["wx_available"][0]) <= 0:
            return None
        row = built.to_dicts()[0]
        weather = {
            column: float(row[column])
            for column in ODI_MATCH_WEATHER_COLUMNS
            if row[column] is not None and math.isfinite(float(row[column]))
        }
        if weather.get("wx_available", 0.0) <= 0:
            return None
        return weather
    except Exception:  # noqa: BLE001 - weather must never break a prediction
        return None


class OdiWeatherProvider:
    """Cached live ODI forecast weather per (venue, venue-local date).

    Successes are cached until venue-local midnight + 6h so conditions
    cannot drift mid-match as forecasts update (the particle-filter
    posterior and prediction caches assume a fixed base model);
    failures are negative-cached for 10 minutes. Capacity 64, per-key
    locks so concurrent live polls fetch once. The fetch itself happens
    outside any prediction lock (callers invoke ``get`` before taking
    ball/sim locks). ``CRICKET_ODI_WEATHER=0`` disables fetching.
    """

    def __init__(
        self,
        venues: dict[str, dict],
        *,
        opener: Callable[..., object] | None = None,
        timeout: float = 3.0,
        capacity: int = 64,
        negative_ttl_seconds: float = 600.0,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._venues = venues
        self._opener = opener
        self._timeout = timeout
        self._capacity = capacity
        self._negative_ttl = negative_ttl_seconds
        self._now = now or (lambda: datetime.now(UTC))
        self._cache: dict[tuple[str, date], tuple[dict[str, float] | None, datetime]] = {}
        self._order: list[tuple[str, date]] = []
        self._locks: dict[tuple[str, date], threading.Lock] = {}
        self._guard = threading.Lock()

    def get(self, venue_id: str | None) -> dict[str, float] | None:
        """Weather dict for a venue today (venue-local), or None."""
        if not venue_id or not odi_weather_enabled():
            return None
        venue = self._venues.get(venue_id)
        if venue is None:
            return None
        try:
            timezone = ZoneInfo(venue["timezone"])
        except Exception:  # noqa: BLE001 - unknown venue data -> median path
            return None
        local_now = self._now().astimezone(timezone)
        key = (venue_id, local_now.date())
        with self._guard:
            lock = self._locks.setdefault(key, threading.Lock())
        with lock:
            now_utc = self._now()
            with self._guard:
                cached = self._cache.get(key)
                if cached is not None and cached[1] > now_utc:
                    return dict(cached[0]) if cached[0] is not None else None
            weather = fetch_odi_forecast_weather(
                venue, key[1], opener=self._opener, timeout=self._timeout
            )
            if weather is not None:
                local_midnight = (local_now + timedelta(days=1)).replace(
                    hour=0, minute=0, second=0, microsecond=0
                )
                expiry = (local_midnight + timedelta(hours=6)).astimezone(UTC)
            else:
                expiry = now_utc + timedelta(seconds=self._negative_ttl)
            with self._guard:
                if key not in self._cache:
                    self._order.append(key)
                self._cache[key] = (weather, expiry)
                while len(self._order) > self._capacity:
                    oldest = self._order.pop(0)
                    self._cache.pop(oldest, None)
                    self._locks.pop(oldest, None)
            return dict(weather) if weather is not None else None
