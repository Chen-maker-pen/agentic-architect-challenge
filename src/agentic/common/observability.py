"""Lightweight AgentOps: structured logs, trace ids, timed spans and counters.

* Every log line carries the current ``trace_id`` so one email / one chat turn /
  one scrape can be followed end to end.
* ``span()`` times a step and logs success or failure with its duration.
* ``metrics`` keeps in-process counters (LLM calls, retries, fallbacks, ...)
  that the CLIs print at the end. In production these would be exported to
  Prometheus/OpenTelemetry; the call sites would not change.
"""

from __future__ import annotations

import contextvars
import json
import logging
import sys
import threading
import time
import uuid
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

_trace_id: contextvars.ContextVar[str] = contextvars.ContextVar("trace_id", default="-")
_configured = False


def new_trace_id(prefix: str = "") -> str:
    tid = f"{prefix}{uuid.uuid4().hex[:12]}"
    _trace_id.set(tid)
    return tid


def current_trace_id() -> str:
    return _trace_id.get()


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": round(record.created, 3),
            "level": record.levelname,
            "logger": record.name,
            "trace_id": getattr(record, "trace_id", "-"),
            "event": record.getMessage(),
        }
        payload.update(getattr(record, "fields", {}) or {})
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


class _PrettyFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        fields = getattr(record, "fields", {}) or {}
        extras = " ".join(f"{k}={v}" for k, v in fields.items())
        tid = getattr(record, "trace_id", "-")
        return f"{record.levelname:<7} [{tid}] {record.name}: {record.getMessage()} {extras}".rstrip()


class _TraceFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.trace_id = current_trace_id()
        return True


def configure_logging(level: str = "INFO", fmt: str = "pretty") -> None:
    """Idempotent logging setup. Logs go to stderr so stdout stays clean for results."""
    global _configured
    root = logging.getLogger("agentic")
    root.setLevel(level)
    if _configured:
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_JsonFormatter() if fmt == "json" else _PrettyFormatter())
    handler.addFilter(_TraceFilter())
    root.addHandler(handler)
    root.propagate = False
    _configured = True


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"agentic.{name}")


def log_event(logger: logging.Logger, event: str, level: int = logging.INFO, **fields: Any) -> None:
    logger.log(level, event, extra={"fields": fields})


class _Metrics:
    """Thread-safe counters + latency samples."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.counters: Counter[str] = Counter()
        self.latencies: dict[str, list[float]] = {}

    def incr(self, name: str, n: int = 1) -> None:
        with self._lock:
            self.counters[name] += n

    def observe(self, name: str, seconds: float) -> None:
        with self._lock:
            self.latencies.setdefault(name, []).append(seconds)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            lat = {
                k: {
                    "count": len(v),
                    "avg_ms": round(1000 * sum(v) / len(v), 1),
                    "max_ms": round(1000 * max(v), 1),
                }
                for k, v in self.latencies.items()
                if v
            }
            return {"counters": dict(self.counters), "latency": lat}

    def reset(self) -> None:
        with self._lock:
            self.counters.clear()
            self.latencies.clear()


metrics = _Metrics()


@contextmanager
def span(logger: logging.Logger, name: str, **fields: Any) -> Iterator[dict[str, Any]]:
    """Time a step. Yields a dict the caller can add result fields to."""
    out: dict[str, Any] = {}
    start = time.perf_counter()
    try:
        yield out
    except Exception as exc:
        dur = time.perf_counter() - start
        metrics.observe(name, dur)
        metrics.incr(f"{name}.error")
        log_event(logger, f"{name}.error", logging.WARNING, ms=round(dur * 1000, 1),
                  error=type(exc).__name__, **fields)
        raise
    dur = time.perf_counter() - start
    metrics.observe(name, dur)
    log_event(logger, f"{name}.ok", logging.DEBUG, ms=round(dur * 1000, 1), **fields, **out)
