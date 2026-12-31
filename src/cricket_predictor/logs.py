"""Structured, alert-ready logging shared by the web app and the CLI.

Every line carries a stable ``event`` name plus machine-readable fields,
so an alert rule matches ``event`` and ``level`` and never the wording of
a message. Events and suggested alerts are catalogued in ``LOGGING.md``
(``tests/test_logs.py`` keeps the two in step).

Levels:

- ``ERROR``   something is broken for a user or a job; worth an alert.
- ``WARNING`` handled or degraded; alert when it repeats.
- ``INFO``    normal activity, for context and rates.

Logs go to stderr: the CLI's JSON results own stdout. The format is JSON
unless stderr is an interactive terminal. Environment overrides:

- ``CRICKET_LOG_LEVEL``  DEBUG, INFO (default), WARNING or ERROR
- ``CRICKET_LOG_FORMAT`` json or text

Never log request bodies, visitor addresses or environment values.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

#: Id of the web request being served; follows work into worker threads.
request_id: ContextVar[str | None] = ContextVar("cricket_request_id", default=None)

_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")
_MAX_TEXT = 2000
_MAX_TRACEBACK = 16_000


def _clip(value: Any) -> Any:
    if isinstance(value, str) and len(value) > _MAX_TEXT:
        return value[:_MAX_TEXT] + "...[truncated]"
    return value


def _payload(record: logging.LogRecord) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
        "level": record.levelname,
        "service": getattr(record, "service", None),
        # Third-party records have no event of their own.
        "event": getattr(record, "event", None) or f"log.{record.name}",
        "msg": _clip(record.getMessage()),
        "logger": record.name,
    }
    rid = request_id.get()
    if rid:
        payload["request_id"] = rid
    for key, value in getattr(record, "fields", {}).items():
        # A field never overwrites the envelope that alert rules rely on.
        payload[f"field_{key}" if key in payload else key] = _clip(value)
    return payload


class JsonFormatter(logging.Formatter):
    """One JSON object per line, tracebacks included."""

    def format(self, record: logging.LogRecord) -> str:
        payload = _payload(record)
        if record.exc_info and record.exc_info[0] is not None:
            payload.setdefault("error_type", record.exc_info[0].__name__)
            payload.setdefault("error", _clip(str(record.exc_info[1])))
            # The end of a traceback is the useful part.
            payload["traceback"] = self.formatException(record.exc_info)[-_MAX_TRACEBACK:]
        return json.dumps(payload, default=str, ensure_ascii=False)


class TextFormatter(logging.Formatter):
    """Readable form of the same record for an interactive terminal."""

    def format(self, record: logging.LogRecord) -> str:
        fields = " ".join(
            f"{key}={value}" for key, value in getattr(record, "fields", {}).items()
        ).replace("\n", " ")
        stamp = datetime.fromtimestamp(record.created, UTC).strftime("%H:%M:%S")
        line = f"{stamp} {record.levelname:<7} {record.getMessage()}"
        if fields:
            line += f"  [{fields}]"
        if record.exc_info and record.exc_info[0] is not None:
            line += "\n" + self.formatException(record.exc_info)
        return line


class _Handler(logging.StreamHandler):
    """Writes to whatever ``sys.stderr`` is now and stamps the service."""

    def __init__(self, service: str) -> None:
        logging.Handler.__init__(self)
        self.service = service

    @property
    def stream(self) -> Any:
        return sys.stderr

    def emit(self, record: logging.LogRecord) -> None:
        record.service = self.service
        super().emit(record)


def log_event(
    logger: logging.Logger,
    level: int,
    event: str,
    message: str,
    *,
    exc_info: Any = None,
    **fields: Any,
) -> None:
    """Log ``message`` under a stable ``event`` name with extra fields."""
    logger.log(
        level,
        "%s",
        message,
        exc_info=exc_info,
        extra={"event": event, "fields": fields},
        stacklevel=2,
    )


def configure_logging(service: str) -> None:
    """Install the handler on the root logger; safe to call repeatedly.

    Only entry points call this (the ASGI module and the CLI), so
    importing the package as a library never changes logging.
    """
    level = os.environ.get("CRICKET_LOG_LEVEL", "INFO").strip().upper()
    style = os.environ.get("CRICKET_LOG_FORMAT", "").strip().lower()
    as_text = style == "text" or (style != "json" and sys.stderr.isatty())

    root = logging.getLogger()
    for existing in [h for h in root.handlers if isinstance(h, _Handler)]:
        root.removeHandler(existing)
    handler = _Handler(service)
    handler.setFormatter(TextFormatter() if as_text else JsonFormatter())
    root.addHandler(handler)

    logger = logging.getLogger("cricket_predictor")
    logger.setLevel(level if level in _LEVELS else "INFO")
    # uvicorn installs its own plain-text handlers before it imports the
    # app. Send its records through ours, and drop its access log, which
    # the app's http.request event replaces.
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        uvicorn_logger = logging.getLogger(name)
        uvicorn_logger.handlers.clear()
        uvicorn_logger.propagate = name != "uvicorn.access"

    if level not in _LEVELS:
        log_event(
            logger,
            logging.WARNING,
            "config.invalid",
            "CRICKET_LOG_LEVEL is not a known level; using INFO",
            setting="CRICKET_LOG_LEVEL",
        )
