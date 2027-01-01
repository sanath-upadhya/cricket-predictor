"""Milestone 14 ODI weather + seed-ensemble + ablation-support tests.

Synthetic fixtures, no network: forecast fetch is exercised through a
fake opener. 2026 stays sealed in every training-side builder.
"""

from __future__ import annotations

import io
import json
import urllib.error
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from cricket_predictor.api.bundle import BundleError, check_bundle
from cricket_predictor.enrichment.weather import (
    ODI_MATCH_WEATHER_COLUMNS,
    ODI_WEATHER_FEATURE_COLUMNS,
    OdiWeatherProvider,
    attach_odi_weather_features,
    build_odi_match_weather,
    fetch_odi_forecast_weather,
    load_venue_reference,
    odi_forecast_url,
)
from cricket_predictor.models.pooled import (
    _gate_vs_reference,
    _load_reference_predictions,
    resolve_feature_columns,
    shipped_feature_columns,
)
from cricket_predictor.models.train import FEATURE_GROUPS
from cricket_predictor.simulator.engine import InitialState, InningsContext, SimulationState
from cricket_predictor.simulator.predictors import FeatureAssembler
from cricket_predictor.simulator.snapshots import (
    BATTER_SNAPSHOT_COLUMNS,
    BOWLER_SNAPSHOT_COLUMNS,
    MATCHUP_SNAPSHOT_COLUMNS,
    VENUE_TEAM_SNAPSHOT_COLUMNS,
    SnapshotBundle,
)

VENUE = {
    "venue_id": "v1",
    "venue_name": "Test Stadium",
    "city": "Kolkata",
    "latitude": 22.5626,
    "longitude": 88.363,
    "timezone": "Asia/Kolkata",
}


def _hourly(days: int = 5, start: datetime = datetime(2025, 3, 19)) -> pl.DataFrame:
    """Hourly fixture; temperature encodes local hour for anchor checks."""
    rows = []
    for i in range(days * 24):
        stamp = start + timedelta(hours=i)
        local = stamp + timedelta(hours=5, minutes=30)
        rows.append(
            {
                "venue_id": "v1",
                "timestamp_utc": stamp,
                "temperature_c": float(local.hour),
                "relative_humidity_pct": 40.0 + local.hour,
                "dew_point_c": 10.0,
                "precipitation_mm": 1.0,
                "cloud_cover_pct": 20.0,
                "pressure_hpa": 1008.0,
                "wind_speed_ms": 3.0,
                "wind_direction_deg": 90.0,
                "wind_gusts_ms": None,
            }
        )
    return pl.DataFrame(rows)


def test_odi_venue_reference_committed() -> None:
    venues = load_venue_reference("data/reference/venues_odi.csv")
    assert venues.height == 281
    assert venues["venue_id"].n_unique() == 281


def test_odi_weather_builder_anchor_and_sealed() -> None:
    matches = pl.DataFrame(
        {
            "match_id": ["m1", "m2", "m3"],
            "venue_id": ["v1", "unknown", "v1"],
            "match_date": [date(2025, 3, 22), date(2025, 3, 22), date(2026, 3, 22)],
        }
    )
    built = build_odi_match_weather(matches, _hourly(), pl.DataFrame([VENUE]))
    assert built["match_id"].to_list() == ["m1", "m2"]  # 2026 sealed out
    row = built.to_dicts()[0]
    assert row["wx_available"] == 1.0
    # Early 04-07 local mean of hour-encoded temperature; morning 07-11.
    # (Hourly stamps are UTC on the hour = :30 local, so local-hour
    # buckets hold the stamp whose local hour matches.)
    assert row["wx_temp_early_c"] == pytest.approx(5.0)
    assert row["wx_temp_morning_c"] == pytest.approx(8.5)
    # No post-anchor leakage: max is over pre-11:00 hours only.
    assert row["wx_temp_morning_max_c"] <= 10.0
    assert row["wx_humidity_rise_pct"] == pytest.approx(3.5)
    assert row["wx_dew_spread_morning_c"] == pytest.approx(8.5 - 10.0)
    assert row["wx_precip_prev_6h_mm"] == pytest.approx(6.0)
    assert row["wx_precip_prev_72h_mm"] == pytest.approx(72.0)
    assert row["wx_wind_dir_sin"] == pytest.approx(1.0)
    assert row["wx_wind_dir_cos"] == pytest.approx(0.0, abs=1e-9)
    unknown = built.to_dicts()[1]
    assert unknown["wx_available"] == 0.0
    assert unknown["wx_temp_morning_c"] is None


def test_attach_odi_weather_interactions() -> None:
    matches = pl.DataFrame(
        {"match_id": ["m1"], "venue_id": ["v1"], "match_date": [date(2025, 3, 22)]}
    )
    match_weather = build_odi_match_weather(matches, _hourly(), pl.DataFrame([VENUE]))
    features = pl.DataFrame({"match_id": ["m1", "m1", "sealed"], "innings_number": [1, 2, 2]})
    attached = attach_odi_weather_features(features, match_weather)
    assert set(ODI_WEATHER_FEATURE_COLUMNS) <= set(attached.columns)
    first, second, sealed = attached.to_dicts()
    assert first["wx_humidity_x_innings2"] == 0.0
    assert second["wx_humidity_x_innings2"] == second["wx_humidity_morning_pct"]
    assert second["wx_dew_spread_x_innings2"] == second["wx_dew_spread_morning_c"]
    assert sealed["wx_available"] == 0.0
    assert sealed["wx_humidity_morning_pct"] is None


def _forecast_payload(match_date: date) -> dict:
    times, temps = [], []
    for day_offset in range(-5, 3):
        day = match_date + timedelta(days=day_offset)
        for hour in range(24):
            times.append(f"{day.isoformat()}T{hour:02d}:00")
            temps.append(20.0 + hour / 10.0)
    n = len(times)
    return {
        "hourly": {
            "time": times,
            "temperature_2m": temps,
            "relative_humidity_2m": [60.0] * n,
            "dew_point_2m": [15.0] * n,
            "precipitation": [0.0] * n,
            "cloud_cover": [10.0] * n,
            "surface_pressure": [1008.0] * n,
            "wind_speed_10m": [3.0] * n,
            "wind_direction_10m": [180.0] * n,
            "wind_gusts_10m": [5.0] * n,
        }
    }


class _Response:
    def __init__(self, payload: dict) -> None:
        self._body = json.dumps(payload).encode()

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_forecast_url_and_fetch_success() -> None:
    url = odi_forecast_url(VENUE)
    assert url.startswith("https://api.open-meteo.com/v1/forecast?")
    assert "past_days=5" in url and "forecast_days=2" in url
    seen: dict = {}

    def opener(request, timeout=None):
        seen["url"] = request.full_url
        seen["timeout"] = timeout
        return _Response(_forecast_payload(date(2026, 1, 15)))

    weather = fetch_odi_forecast_weather(VENUE, date(2026, 1, 15), opener=opener)
    assert weather is not None
    assert weather["wx_available"] == 1.0
    assert set(weather) <= set(ODI_MATCH_WEATHER_COLUMNS)
    assert seen["timeout"] == 3.0  # 3s, no retries in request path


def test_forecast_fetch_failure_falls_back_to_none() -> None:
    def timeout_opener(request, timeout=None):
        raise TimeoutError("slow")

    def rate_limited(request, timeout=None):
        raise urllib.error.HTTPError(
            request.full_url, 429, "Too Many Requests", hdrs={}, fp=io.BytesIO(b"{}")
        )

    def malformed(request, timeout=None):
        return _Response({"hourly": {"time": []}})

    for opener in (timeout_opener, rate_limited, malformed):
        assert fetch_odi_forecast_weather(VENUE, date(2026, 1, 15), opener=opener) is None


def test_weather_provider_cache_negative_and_kill_switch(monkeypatch) -> None:
    calls = {"n": 0}

    def opener(request, timeout=None):
        calls["n"] += 1
        return _Response(_forecast_payload(date(2026, 1, 15)))

    now = datetime(2026, 1, 15, 4, 0, tzinfo=UTC)  # 09:30 Kolkata
    provider = OdiWeatherProvider({"v1": VENUE}, opener=opener, now=lambda: now)
    assert provider.get("v1") is not None
    assert provider.get("v1") is not None
    assert calls["n"] == 1  # success cached per (venue, local date)
    assert provider.get("unknown-venue") is None
    assert provider.get(None) is None

    monkeypatch.setenv("CRICKET_ODI_WEATHER", "0")
    killed = OdiWeatherProvider({"v1": VENUE}, opener=opener, now=lambda: now)
    assert killed.get("v1") is None
    assert calls["n"] == 1  # kill switch: no fetch at all
    monkeypatch.delenv("CRICKET_ODI_WEATHER")

    failures = {"n": 0}

    def failing(request, timeout=None):
        failures["n"] += 1
        raise TimeoutError("slow")

    clock = {"now": now}
    provider = OdiWeatherProvider({"v1": VENUE}, opener=failing, now=lambda: clock["now"])
    assert provider.get("v1") is None
    assert provider.get("v1") is None
    assert failures["n"] == 1  # 10-minute negative cache
    clock["now"] = now + timedelta(minutes=11)
    assert provider.get("v1") is None
    assert failures["n"] == 2  # retried after negative TTL


def _bundle(order: tuple[str, ...], pool: tuple[str, ...]) -> SnapshotBundle:
    bundle = SnapshotBundle()
    for player_id in order:
        bundle.batter[player_id] = {c: 1.0 for c in BATTER_SNAPSHOT_COLUMNS}
    for player_id in pool:
        bundle.bowler[player_id] = {c: 1.0 for c in BOWLER_SNAPSHOT_COLUMNS}
    for batter_id in order:
        for bowler_id in pool:
            bundle.matchup[(batter_id, bowler_id)] = {c: 0.5 for c in MATCHUP_SNAPSHOT_COLUMNS}
    bundle.venue_team = {c: 1.0 for c in VENUE_TEAM_SNAPSHOT_COLUMNS}
    return bundle


def _context(match_format: str, weather: dict | None, innings: int = 2) -> InningsContext:
    order = tuple(f"bat{i}" for i in range(11))
    pool = tuple(f"bowl{i}" for i in range(5))
    return InningsContext(
        batting_team="A",
        bowling_team="B",
        batting_order=order,
        bowling_pool=pool,
        competition="odi" if match_format == "ODI" else "ipl",
        venue_id="v1",
        innings_number=innings,
        target_runs=250 if innings == 2 else None,
        total_legal_balls=300 if match_format == "ODI" else 120,
        max_bowler_overs=10 if match_format == "ODI" else 4,
        match_format=match_format,
        overs_per_innings=50 if match_format == "ODI" else 20,
        snapshot=_bundle(order, pool),
        weather=weather,
    )


def test_assembler_odi_weather_and_wx_available_by_format() -> None:
    weather = {
        "wx_available": 1.0,
        "wx_humidity_morning_pct": 70.0,
        "wx_dew_spread_morning_c": 4.0,
        "wx_temp_morning_c": 28.0,
    }
    odi = _context("ODI", weather, innings=2)
    odi_no_weather = _context("ODI", None, innings=1)
    t20 = _context("T20", weather, innings=2)  # weather ignored off-route
    contexts = [odi, odi_no_weather, t20]
    assembler = FeatureAssembler()
    assembler.prepare(contexts)
    state = SimulationState(contexts, [1, 1, 1], [InitialState(), InitialState(), InitialState()])
    state.ensure_bowler(np.arange(3))
    features = assembler.assemble(state, np.arange(3))
    assert features["wx_available"].tolist() == [1.0, 0.0, 0.0]
    assert features["wx_humidity_morning_pct"][0] == 70.0
    assert np.isnan(features["wx_humidity_morning_pct"][1])  # median impute
    assert np.isnan(features["wx_humidity_morning_pct"][2])
    # Second-innings interactions exactly as training.
    assert features["wx_humidity_x_innings2"][0] == 70.0
    assert features["wx_dew_spread_x_innings2"][0] == 4.0
    assert set(ODI_WEATHER_FEATURE_COLUMNS) <= set(features)


def test_feature_subset_selection() -> None:
    # Shipped preset lengths match shipped encoders (T20 predates the
    # seven format-state columns; ODI matches shipped groups exactly).
    assert len(shipped_feature_columns("t20")) == 125
    assert len(shipped_feature_columns("odi")) == 132
    assert "overs_per_innings" not in shipped_feature_columns("t20")
    assert "overs_per_innings" in shipped_feature_columns("odi")

    rem = resolve_feature_columns(("shipped", "remaining_bat", "remaining_bowl"), "odi")
    assert rem is not None and len(rem) == 132 + 20
    assert set(FEATURE_GROUPS["remaining_bat"]) <= set(rem)
    exp = resolve_feature_columns(("shipped", "experience"), "test")
    assert exp is not None and len(exp) == 132 + 34
    venue = resolve_feature_columns(("shipped", "venue_physics"), "t20")
    assert venue is not None and len(venue) == 125 + 4
    attr_age = resolve_feature_columns(("shipped", "attributes", "age"), "odi")
    assert attr_age is not None and len(attr_age) == 132 + 8 + 9
    # Entity identity never tabular; no duplicates.
    for columns in (rem, exp, venue, attr_age):
        assert len(columns) == len(set(columns))
        assert not {"batting_team", "bowling_team", "competition"} & set(columns)
    assert resolve_feature_columns(None, "odi") is None
    with pytest.raises(ValueError, match="Unknown feature groups"):
        resolve_feature_columns(("shipped", "nope"), "odi")


def test_reference_predictions_join_and_gate(tmp_path: Path) -> None:
    validation = pl.DataFrame({"delivery_id": ["d2", "d1", "d3"], "match_id": ["m1", "m1", "m2"]})
    outcomes = ["0", "1", "2", "3", "4", "5", "6", "wicket", "wide", "no_ball"]
    reference = pl.DataFrame(
        {
            "delivery_id": ["d1", "d2", "d3"],
            **{f"pooled_pooled_p_{o}": [0.1, 0.1, 0.1] for o in outcomes},
        }
    )
    path = tmp_path / "validation_predictions.parquet"
    reference.write_parquet(path)
    proba = _load_reference_predictions(path, "pooled_pooled", validation)
    assert proba.shape == (3, 10)
    with pytest.raises(ValueError, match="missing columns"):
        _load_reference_predictions(path, "pooled_all", validation)

    # Identical probabilities: diff 0, gate cannot pass (CI not below 0).
    y = np.zeros(3, dtype=np.int64)
    runs = np.zeros(3)
    mean_runs = np.zeros(10)
    gate = _gate_vs_reference(
        y, proba, proba.copy(), runs, mean_runs, validation["match_id"].to_numpy()
    )
    assert gate["log_loss"] == pytest.approx(gate["reference_log_loss"])
    assert gate["passed"] is False


def _write_v7_bundle(bundle: Path, ensemble_seeds: dict, *, odi_weather: bool = False) -> None:
    routes = {
        "pooled": "state/pooled",
        "odi_pooled": "state/odi_pooled",
        "test_pooled": "state/test_pooled",
    }
    for route, state_dir in routes.items():
        (bundle / "models" / route).mkdir(parents=True)
        (bundle / state_dir).mkdir(parents=True)
        columns = (
            list(ODI_WEATHER_FEATURE_COLUMNS) if (odi_weather and route == "odi_pooled") else []
        )
        (bundle / "models" / route / "encoder.json").write_text(json.dumps({"columns": columns}))
        (bundle / "models" / route / "vocabs.json").write_text("{}")
        seeds = ensemble_seeds.get(route, [42])
        (bundle / "models" / route / "metrics.json").write_text(
            json.dumps({"final_runs": [{"seed": seed} for seed in seeds]})
        )
        for seed in seeds:
            (bundle / "models" / route / f"full_seed{seed}.pt").write_bytes(b"x")
        (bundle / state_dir / "snapshots.npz").write_bytes(b"x")
        (bundle / state_dir / "snapshots_index.json").write_text("{}")
    (bundle / "data").mkdir(parents=True, exist_ok=True)
    for name in (
        "state/event_table.npz",
        "state/event_table_odi.npz",
        "state/event_table_test.npz",
        "state/test_time_budget.npz",
        "state/test_follow_on.json",
        "data/metadata.json",
        "data/history.npz",
        "data/history_index.json",
        "data/history_odi.npz",
        "data/history_odi_index.json",
    ):
        (bundle / name).write_bytes(b"x")
    if odi_weather:
        (bundle / "data" / "venues_odi.json").write_text("{}")
    manifest = {
        "bundle_format_version": 7,
        "model_version": "m14-test",
        "dual_bundle": False,
        "odi_dual_bundle": False,
        "test_dual_bundle": False,
        "odi_weather_enabled": odi_weather,
        "weather_source": "Open-Meteo (CC BY 4.0)",
        "ensemble_seeds": ensemble_seeds,
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest))


def test_check_bundle_v7_seed_set_validation(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    _write_v7_bundle(
        bundle,
        {"pooled": [42, 43, 44, 45, 46], "odi_pooled": [42, 43, 44], "test_pooled": [42, 43, 44]},
    )
    assert check_bundle(bundle)["bundle_format_version"] == 7

    # Stray checkpoint not in the manifest seed set: exact validation.
    (bundle / "models" / "pooled" / "full_seed99.pt").write_bytes(b"x")
    with pytest.raises(BundleError, match="ensemble_seeds"):
        check_bundle(bundle)
    (bundle / "models" / "pooled" / "full_seed99.pt").unlink()

    # Missing route in ensemble_seeds.
    manifest = json.loads((bundle / "manifest.json").read_text())
    del manifest["ensemble_seeds"]["test_pooled"]
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(BundleError, match="ensemble_seeds"):
        check_bundle(bundle)


def test_check_bundle_v7_odi_weather_requirements(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    _write_v7_bundle(
        bundle,
        {"pooled": [42], "odi_pooled": [42], "test_pooled": [42]},
        odi_weather=True,
    )
    assert check_bundle(bundle)["odi_weather_enabled"] is True
    (bundle / "data" / "venues_odi.json").unlink()
    with pytest.raises(BundleError, match="venues_odi"):
        check_bundle(bundle)


def test_copy_variant_model_returns_seeds(tmp_path: Path) -> None:
    from cricket_predictor.api.bundle import _copy_variant_model

    artifacts = tmp_path / "artifacts"
    variant_dir = artifacts / "pooled_weather"
    variant_dir.mkdir(parents=True)
    (variant_dir / "encoder.json").write_text(json.dumps({"columns": []}))
    (variant_dir / "vocabs.json").write_text("{}")
    for seed in (42, 43, 44, 45, 46):
        (variant_dir / f"full_seed{seed}.pt").write_bytes(b"x")
    metrics = {
        "config": {},
        "variants": {
            "pooled_weather": {
                "tabular_dim": 170,
                "vocab_sizes": {},
                "final_runs": [{"seed": seed} for seed in (42, 43, 44, 45, 46)],
            }
        },
    }
    seeds = _copy_variant_model(
        artifacts, metrics, "pooled_weather", tmp_path / "bundle" / "models" / "odi_pooled"
    )
    assert seeds == [42, 43, 44, 45, 46]


def test_history_store_weather_for() -> None:
    from cricket_predictor.whatif import HistoryStore

    store = object.__new__(HistoryStore)
    store.index = {"match_weather_columns": list(ODI_MATCH_WEATHER_COLUMNS)}
    matrix = np.full((2, len(ODI_MATCH_WEATHER_COLUMNS)), np.nan, dtype=np.float32)
    matrix[0, 0] = 1.0
    matrix[0, 5] = 70.0
    matrix[1, 0] = 0.0
    store.arrays = {"match_weather": matrix}
    weather = store.weather_for(0)
    assert weather is not None and weather["wx_humidity_morning_pct"] == 70.0
    assert store.weather_for(1) is None  # wx_available=0 -> median path
    store.index = {}
    store.arrays = {}
    assert store.weather_for(0) is None  # old bundle without weather
