"""Logging contract: alerts depend on these events, levels and fields."""

from __future__ import annotations

import json
import logging
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from cricket_predictor import cli
from cricket_predictor.live import EspnCrawlerAdapter, FeedError, LiveFeedService
from cricket_predictor.logs import JsonFormatter, configure_logging, log_event

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from cricket_predictor.api import app as app_module  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def _events(caplog: pytest.LogCaptureFixture, name: str) -> list[logging.LogRecord]:
    return [r for r in caplog.records if getattr(r, "event", None) == name]


@pytest.fixture(autouse=True)
def _capture_info(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="cricket_predictor")


class _Service:
    model_version = "test"
    supported_competitions = {"ipl"}

    def __init__(self, error: Exception) -> None:
        self.error = error

    def whatif_detail(self, match_id: str) -> dict:
        raise self.error


def _client(error: Exception) -> TestClient:
    app = app_module.create_app(service=_Service(error))
    return TestClient(app, raise_server_exceptions=False)


def test_json_line_is_parseable_and_fields_cannot_forge_the_envelope() -> None:
    logger = logging.getLogger("cricket_predictor.test")
    seen: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda record: seen.append(JsonFormatter().format(record))
    logger.addHandler(handler)
    try:
        try:
            raise ValueError("bad\ninput")
        except ValueError as exc:
            log_event(
                logger, logging.ERROR, "x.y", "100% broken\nline", exc_info=exc, service="fake", n=1
            )
    finally:
        logger.removeHandler(handler)
    assert "\n" not in seen[0]
    line = json.loads(seen[0])
    assert (line["level"], line["event"], line["n"]) == ("ERROR", "x.y", 1)
    assert line["field_service"] == "fake"
    assert line["error_type"] == "ValueError"
    assert "Traceback" in line["traceback"]


def test_configure_is_idempotent_and_writes_json_to_stderr(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CRICKET_LOG_LEVEL", "loud")
    configure_logging("svc")
    configure_logging("svc")
    capsys.readouterr()
    log_event(logging.getLogger("cricket_predictor.t"), logging.INFO, "a.b", "hello")
    captured = capsys.readouterr()
    assert captured.out == ""
    lines = captured.err.splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["service"] == "svc"


def test_unhandled_exception_is_logged_with_route(caplog: pytest.LogCaptureFixture) -> None:
    response = _client(RuntimeError("boom")).get("/api/whatif/matches/42")
    assert response.status_code == 500
    assert _events(caplog, "http.unhandled_exception")[0].exc_info
    (request,) = _events(caplog, "http.request")
    assert request.levelno == logging.ERROR
    assert request.fields["status"] == 500
    assert request.fields["route"] == "/api/whatif/matches/{match_id}"


def test_rejection_keeps_reason_and_response_carries_request_id(
    caplog: pytest.LogCaptureFixture,
) -> None:
    response = _client(ValueError("Unknown match_id '42'")).get("/api/whatif/matches/42")
    assert response.status_code == 404
    assert re.fullmatch(r"[0-9a-f]{16}", response.headers["X-Request-ID"])
    (rejected,) = _events(caplog, "request.rejected")
    assert rejected.fields["error"] == "Unknown match_id '42'"
    assert _events(caplog, "http.request")[0].levelno == logging.INFO


def test_unexpected_bundle_error_is_logged(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unreadable(_: str) -> None:
        raise PermissionError("/bundle/manifest.json")

    monkeypatch.setattr(app_module, "PredictorService", unreadable)
    client = TestClient(app_module.create_app(), raise_server_exceptions=False)
    assert client.get("/api/metadata").status_code == 500
    assert _events(caplog, "bundle.load_failed")


def test_client_errors_are_logged_and_capped(caplog: pytest.LogCaptureFixture) -> None:
    client = _client(ValueError())
    body = {"kind": "error", "message": "x is undefined"}
    for _ in range(app_module.CLIENT_ERRORS_PER_MINUTE + 5):
        assert client.post("/api/client-errors", json=body).status_code == 204
    # A minute boundary can fall inside the loop, hence a range.
    assert 30 <= len(_events(caplog, "client.error")) <= 35
    too_long = {"kind": "error", "message": "x" * 501}
    assert client.post("/api/client-errors", json=too_long).status_code == 422


class _Source:
    def __init__(self, name: str, result: object) -> None:
        self.name = name
        self.result = result

    def list_matches(self) -> object:
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def test_failed_source_is_logged_even_when_fallback_works(
    caplog: pytest.LogCaptureFixture,
) -> None:
    service = LiveFeedService([_Source("first", FeedError("403")), _Source("second", [])])
    assert service.list_matches()["available"] is True
    assert _events(caplog, "live.source_failed")[0].fields["source"] == "first"
    assert _events(caplog, "live.no_matches")[0].fields["source"] == "second"
    assert not _events(caplog, "live.fetch_failed")


def test_total_feed_outage_is_error_then_recovers(caplog: pytest.LogCaptureFixture) -> None:
    now = [0.0]
    source = _Source("only", FeedError("down"))
    service = LiveFeedService(source, clock=lambda: now[0])
    service.list_matches()
    (failed,) = _events(caplog, "live.fetch_failed")
    assert failed.levelno == logging.ERROR
    assert failed.fields["consecutive_failures"] == 1
    source.result = []
    now[0] = 1000.0
    service.list_matches()
    assert _events(caplog, "live.recovered")


def test_unknown_live_match_id_does_not_raise_an_error_alert(
    caplog: pytest.LogCaptureFixture,
) -> None:
    LiveFeedService(EspnCrawlerAdapter(lambda _: {})).get_match("made-up")
    assert _events(caplog, "live.fetch_failed")[0].levelno == logging.WARNING


@pytest.mark.parametrize("bad", [np.nan, -1.0])
def test_bad_model_output_is_logged_once(caplog: pytest.LogCaptureFixture, bad: float) -> None:
    from cricket_predictor.simulator.engine import EventTable, InningsContext, simulate

    class Broken:
        def predict(self, state: object, active_idx: np.ndarray) -> np.ndarray:
            return np.full((len(active_idx), 10), bad)

    context = InningsContext(
        batting_team="A",
        bowling_team="B",
        batting_order=tuple(f"b{i}" for i in range(11)),
        bowling_pool=tuple(f"w{i}" for i in range(6)),
    )
    try:
        simulate([context], Broken(), EventTable.canonical(), n_sims=5, seed=1)
    except ValueError:
        assert bad == -1.0
    (event,) = _events(caplog, "model.invalid_output")
    assert event.levelno == logging.ERROR


def test_cli_failure_is_logged_and_still_raises(
    caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    with pytest.raises(FileNotFoundError):
        cli.main(["build-t20", "--raw-dir", str(tmp_path)])
    (failed,) = _events(caplog, "job.failed")
    assert failed.fields["command"] == "build-t20"
    assert not _events(caplog, "job.completed")


def test_deploy_script_log_line_is_valid_json() -> None:
    script = (REPO / "deploy/auto-deploy.sh").read_text()
    function = script[script.index("log() {") : script.index('cd "$APP_DIR"')]
    message = 'path C:\\x "quoted"\n\tnext'
    result = subprocess.run(
        ["bash", "-c", function + '\nlog ERROR deploy.failed "$1"', "bash", message],
        capture_output=True,
        text=True,
        check=True,
    )
    line = json.loads(result.stdout)
    assert (line["level"], line["event"]) == ("ERROR", "deploy.failed")
    assert line["msg"] == 'path C:\\x "quoted"  next'


def test_every_event_is_documented() -> None:
    name = r"[a-z_]+\.[a-z_]+"
    used: set[str] = set()
    for path in set((REPO / "src").rglob("*.py")) - {REPO / "src/cricket_predictor/logs.py"}:
        used |= set(re.findall(rf'log_event\([\s\S]*?"({name})"', path.read_text()))
    used |= set(
        re.findall(
            rf'log\(\s*"[A-Z]+",\s*"({name})"', (REPO / "deploy/bundle_deploy.py").read_text()
        )
    )
    used |= set(re.findall(rf"log [A-Z]+ ({name}) ", (REPO / "deploy/auto-deploy.sh").read_text()))
    documented: set[str] = set()
    for row in (REPO / "LOGGING.md").read_text().splitlines():
        if row.startswith("| `"):
            documented |= set(re.findall(rf"`({name})`", row.split("|")[1]))
    assert len(used) > 40
    assert used == documented
