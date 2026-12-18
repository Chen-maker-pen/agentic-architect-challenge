"""Provider-agnostic LLM client with retries, timeouts, a circuit breaker and
schema-validated JSON output.

Design notes
------------
* Agents depend on the small :class:`LLMClient` protocol, never on a vendor SDK,
  so Gemini can be swapped for OpenAI/Claude/a local model by adding one class.
* Every failure mode ends in a typed :class:`LLMError`. Callers catch it and use
  a deterministic fallback, so an outage degrades quality instead of crashing.
* :class:`OfflineLLM` always raises :class:`LLMUnavailable`. It is what runs when
  no API key is configured (and in CI), which exercises the fallback paths.
"""

from __future__ import annotations

import json
import logging
import random
import re
import threading
import time
from collections import deque
from typing import Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from .config import Settings, get_settings
from .observability import get_logger, log_event, metrics

T = TypeVar("T", bound=BaseModel)
log = get_logger("llm")


class LLMError(RuntimeError):
    """Base class: the LLM could not produce a usable answer."""


class LLMUnavailable(LLMError):
    """No LLM configured, or the circuit breaker is open."""


class LLMBadOutput(LLMError):
    """The model answered but the output failed validation."""


class LLMClient(Protocol):
    name: str

    def generate(self, prompt: str, *, system: str | None = None,
                 max_tokens: int = 1024, temperature: float = 0.2) -> str: ...

    def generate_json(self, prompt: str, schema: type[T], *, system: str | None = None,
                      max_tokens: int = 1024, temperature: float = 0.0) -> T: ...


class CircuitBreaker:
    """Stop calling a failing provider for ``cooldown_s`` after ``threshold``
    consecutive failures. Protects latency and quota under an outage."""

    def __init__(self, threshold: int = 5, cooldown_s: float = 30.0) -> None:
        self.threshold = threshold
        self.cooldown_s = cooldown_s
        self._failures = 0
        self._opened_at: float | None = None
        self._lock = threading.Lock()

    def allow(self) -> bool:
        with self._lock:
            if self._opened_at is None:
                return True
            if time.monotonic() - self._opened_at >= self.cooldown_s:
                self._opened_at = None  # half-open: let one call try
                self._failures = self.threshold - 1
                return True
            return False

    def record(self, ok: bool) -> None:
        with self._lock:
            if ok:
                self._failures, self._opened_at = 0, None
                return
            self._failures += 1
            if self._failures >= self.threshold and self._opened_at is None:
                self._opened_at = time.monotonic()
                metrics.incr("llm.circuit_open")
                log_event(log, "llm.circuit_open", failures=self._failures)


class RateLimiter:
    """Sliding-window limiter (requests per minute) shared by all threads."""

    def __init__(self, rpm: int) -> None:
        self.rpm = rpm
        self._paused_until = 0.0
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()

    def pause(self, seconds: float) -> None:
        """After a 429, hold back ALL threads, not just the one that was refused."""
        with self._lock:
            self._paused_until = max(self._paused_until, time.monotonic() + seconds)

    def acquire(self) -> None:
        while True:
            with self._lock:
                wait = self._paused_until - time.monotonic()
            if wait <= 0:
                break
            time.sleep(min(wait, 5))
        if self.rpm <= 0:
            return
        while True:
            with self._lock:
                now = time.monotonic()
                while self._calls and now - self._calls[0] > 60:
                    self._calls.popleft()
                if len(self._calls) < self.rpm:
                    self._calls.append(now)
                    return
                wait = 60 - (now - self._calls[0])
            time.sleep(min(max(wait, 0.05), 5))


_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def parse_json_model(text: str, schema: type[T]) -> T:
    """Validate model output against a pydantic schema, tolerating code fences."""
    raw = text.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw[raw.find("{"):] if "{" in raw else raw
    try:
        return schema.model_validate_json(raw)
    except (ValidationError, ValueError):
        match = _JSON_BLOCK.search(raw)
        if match:
            try:
                return schema.model_validate(json.loads(match.group(0)))
            except (ValidationError, ValueError) as exc:
                raise LLMBadOutput(f"invalid JSON for {schema.__name__}: {exc}") from exc
        raise LLMBadOutput(f"no JSON object in output for {schema.__name__}") from None


class GeminiClient:
    """Google Gemini via the official ``google-genai`` SDK."""

    name = "gemini"

    def __init__(self, settings: Settings | None = None, rpm: int | None = None) -> None:
        from google import genai  # imported lazily so offline mode needs no SDK init
        from google.genai import types

        self._types = types
        self.settings = settings or get_settings()
        self.model = self.settings.gemini_model
        self._client = genai.Client(
            api_key=self.settings.gemini_api_key,
            http_options=types.HttpOptions(timeout=int(self.settings.llm_timeout_s * 1000)),
        )
        self.breaker = CircuitBreaker()
        # Free-tier keys allow only a few requests per minute: pace calls up front
        # instead of hitting 429s (LLM_RPM=0 disables pacing for paid keys).
        self.limiter = RateLimiter(self.settings.llm_rpm if rpm is None else rpm)

    # -- public API -------------------------------------------------------
    def generate(self, prompt: str, *, system: str | None = None,
                 max_tokens: int = 1024, temperature: float = 0.2) -> str:
        cfg = self._types.GenerateContentConfig(
            system_instruction=system, temperature=temperature, max_output_tokens=max_tokens)
        return self._call(prompt, cfg, purpose="text")

    def generate_json(self, prompt: str, schema: type[T], *, system: str | None = None,
                      max_tokens: int = 1024, temperature: float = 0.0) -> T:
        cfg = self._types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            max_output_tokens=max_tokens,
            response_mime_type="application/json",
            response_schema=schema,  # the SDK converts the pydantic model to Gemini's schema
        )
        last: Exception | None = None
        # One extra attempt if the model returns malformed JSON.
        for _ in range(2):
            text = self._call(prompt, cfg, purpose=schema.__name__)
            try:
                return parse_json_model(text, schema)
            except LLMBadOutput as exc:
                metrics.incr("llm.bad_output")
                log_event(log, "llm.bad_output", schema=schema.__name__)
                last = exc
        raise LLMBadOutput(str(last))

    # -- internals --------------------------------------------------------
    def _call(self, prompt: str, cfg: object, purpose: str) -> str:
        if not self.breaker.allow():
            metrics.incr("llm.short_circuited")
            raise LLMUnavailable("circuit breaker open")
        retries = self.settings.llm_max_retries
        for attempt in range(retries + 1):
            self.limiter.acquire()
            start = time.perf_counter()
            try:
                resp = self._client.models.generate_content(
                    model=self.model, contents=prompt, config=cfg)
                text = (resp.text or "").strip()
                if not text:
                    raise LLMBadOutput("empty response (possibly blocked by safety filters)")
                dur = time.perf_counter() - start
                usage = getattr(resp, "usage_metadata", None)
                metrics.incr("llm.calls")
                metrics.observe("llm.latency", dur)
                if usage is not None:
                    metrics.incr("llm.tokens_in", getattr(usage, "prompt_token_count", 0) or 0)
                    metrics.incr("llm.tokens_out", getattr(usage, "candidates_token_count", 0) or 0)
                log_event(log, "llm.ok", purpose=purpose, ms=round(dur * 1000), attempt=attempt)
                self.breaker.record(True)
                return text
            except Exception as exc:  # SDK raises many types; classify below
                metrics.incr("llm.errors")
                rate_limited = _status(exc) == 429
                if rate_limited:
                    metrics.incr("llm.rate_limited")
                retryable = _is_retryable(exc) and not _is_daily_quota(exc)
                final = not retryable or attempt == retries
                # Retries are expected noise (INFO); a final failure is shown (WARNING).
                log_event(log, "llm.error", logging.WARNING if final else logging.INFO,
                          purpose=purpose, attempt=attempt, error=type(exc).__name__,
                          status=_status(exc), retryable=retryable, detail=str(exc)[:300])
                if final:
                    # A rate limit means "slow down", not "provider is broken": it must not
                    # open the circuit breaker and switch every later email to fallbacks.
                    if not rate_limited:
                        self.breaker.record(False)
                    if isinstance(exc, LLMError):
                        raise
                    raise LLMError(f"{type(exc).__name__}: {str(exc)[:300]}") from exc
                metrics.incr("llm.retries")
                if rate_limited:
                    # Wait as long as the API asks (retryDelay), else back off hard.
                    delay = _retry_after(exc) or min(60.0, 4.0 * 2**attempt)
                    self.limiter.pause(delay)
                    time.sleep(delay + random.uniform(0, 1))
                else:
                    # Exponential backoff with full jitter: 0.5s, 1s, 2s ... capped at 8s.
                    time.sleep(random.uniform(0, min(8.0, 0.5 * 2**attempt)))
        raise LLMError("unreachable")


def _status(exc: Exception) -> int | None:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if isinstance(code, int):
        return code
    m = re.match(r"\s*(\d{3})\b", str(exc))  # google-genai: "429 RESOURCE_EXHAUSTED. {...}"
    return int(m.group(1)) if m else None


_RETRY_DELAY = re.compile(r"retry(?:_?delay| in)['\"]?\s*[:=]?\s*['\"]?(\d+(?:\.\d+)?)\s*s", re.IGNORECASE)


def _retry_after(exc: Exception) -> float | None:
    """Gemini's 429 body says how long to wait, e.g. 'retryDelay': '27s'."""
    m = _RETRY_DELAY.search(str(exc))
    return min(90.0, float(m.group(1))) if m else None


def _is_daily_quota(exc: Exception) -> bool:
    """A per-day quota will not reset by retrying in a few seconds."""
    return _status(exc) == 429 and bool(re.search(r"per ?day|PerDay", str(exc)))


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, LLMBadOutput):
        return True
    code = _status(exc)
    if isinstance(code, int):
        return code in (408, 429) or code >= 500
    name = type(exc).__name__.lower()
    return any(s in name for s in ("timeout", "connection", "unavailable", "servererror"))


class OfflineLLM:
    """Used when no API key is configured. Always unavailable, which makes every
    component take its deterministic fallback path."""

    name = "offline"

    def generate(self, prompt: str, **_: object) -> str:
        metrics.incr("llm.offline")
        raise LLMUnavailable("offline mode: no GEMINI_API_KEY configured")

    def generate_json(self, prompt: str, schema: type[T], **_: object) -> T:
        metrics.incr("llm.offline")
        raise LLMUnavailable("offline mode: no GEMINI_API_KEY configured")


def build_llm(settings: Settings | None = None) -> LLMClient:
    settings = settings or get_settings()
    if settings.llm_mode == "gemini":
        return GeminiClient(settings)
    return OfflineLLM()
