from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel

from agentic.common import llm as llm_mod
from agentic.common.config import Settings
from agentic.common.llm import (
    CircuitBreaker,
    GeminiClient,
    LLMBadOutput,
    LLMError,
    LLMUnavailable,
    parse_json_model,
)


class Out(BaseModel):
    answer: str


def test_parse_json_accepts_code_fences_and_prose():
    assert parse_json_model('```json\n{"answer": "hi"}\n```', Out).answer == "hi"
    assert parse_json_model('Sure! {"answer": "hi"} hope that helps', Out).answer == "hi"


def test_parse_json_rejects_wrong_shape():
    with pytest.raises(LLMBadOutput):
        parse_json_model('{"other": 1}', Out)


def test_circuit_breaker_opens_and_recovers(monkeypatch):
    t = [0.0]
    monkeypatch.setattr(llm_mod.time, "monotonic", lambda: t[0])
    cb = CircuitBreaker(threshold=2, cooldown_s=10)
    cb.record(False)
    assert cb.allow()
    cb.record(False)
    assert not cb.allow()          # open
    t[0] = 11
    assert cb.allow()              # half-open after cooldown
    cb.record(True)
    assert cb.allow() and cb._failures == 0


class ApiError(Exception):
    def __init__(self, code):
        super().__init__(f"HTTP {code}")
        self.code = code


@pytest.fixture
def gemini(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(llm_mod.time, "sleep", sleeps.append)
    s = Settings(gemini_api_key="test-key", gemini_model="gemini-test", llm_mode="gemini",
                 llm_timeout_s=5, llm_max_retries=2, llm_rpm=0, log_level="INFO",
                 log_format="pretty")
    client = GeminiClient(s)
    client._client = MagicMock()
    client.sleeps = sleeps
    client.limiter.pause = lambda seconds: None  # tested separately below; keeps tests instant
    return client


def resp(text):
    return SimpleNamespace(text=text, usage_metadata=None)


def test_retries_transient_errors_then_succeeds(gemini):
    gemini._client.models.generate_content.side_effect = [ApiError(503), ApiError(429), resp("ok")]
    assert gemini.generate("hi") == "ok"
    assert gemini._client.models.generate_content.call_count == 3


def test_does_not_retry_client_errors(gemini):
    gemini._client.models.generate_content.side_effect = [ApiError(400)]
    with pytest.raises(LLMError):
        gemini.generate("hi")
    assert gemini._client.models.generate_content.call_count == 1


def test_invalid_json_is_retried_once(gemini):
    gemini._client.models.generate_content.side_effect = [resp("not json"), resp('{"answer":"y"}')]
    assert gemini.generate_json("q", Out).answer == "y"


def test_breaker_short_circuits_after_repeated_failures(gemini):
    gemini.breaker = CircuitBreaker(threshold=1, cooldown_s=60)
    gemini._client.models.generate_content.side_effect = ApiError(400)
    with pytest.raises(LLMError):
        gemini.generate("a")
    with pytest.raises(LLMUnavailable):
        gemini.generate("b")


class GenaiStyleError(Exception):
    """Mimics google-genai's ClientError text: status first, then the JSON body."""


RATE_LIMIT_BODY = ("429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your "
                   "current quota', 'details': [{'@type': 'type.googleapis.com/google.rpc.RetryInfo', "
                   "'retryDelay': '27s'}]}}")


def test_rate_limit_waits_as_long_as_the_api_asks(gemini):
    gemini._client.models.generate_content.side_effect = [GenaiStyleError(RATE_LIMIT_BODY),
                                                          resp("ok")]
    assert gemini.generate("hi") == "ok"
    assert any(27 <= s <= 28 for s in gemini.sleeps)


def test_rate_limits_do_not_open_the_circuit_breaker(gemini):
    gemini.breaker = CircuitBreaker(threshold=1, cooldown_s=60)
    gemini._client.models.generate_content.side_effect = GenaiStyleError(RATE_LIMIT_BODY)
    with pytest.raises(LLMError):
        gemini.generate("a")
    assert gemini.breaker.allow()  # still closed: later calls are paced, not short-circuited


def test_daily_quota_is_not_retried(gemini):
    gemini._client.models.generate_content.side_effect = [
        GenaiStyleError("429 RESOURCE_EXHAUSTED. quotaId: GenerateRequestsPerDayPerProjectPerModel")]
    with pytest.raises(LLMError):
        gemini.generate("a")
    assert gemini._client.models.generate_content.call_count == 1


def test_rate_limiter_pause_holds_back_callers(monkeypatch):
    t = [100.0]
    slept: list[float] = []
    monkeypatch.setattr(llm_mod.time, "monotonic", lambda: t[0])

    def fake_sleep(sec):
        slept.append(sec)
        t[0] += sec

    monkeypatch.setattr(llm_mod.time, "sleep", fake_sleep)
    lim = llm_mod.RateLimiter(rpm=0)
    lim.pause(12)
    lim.acquire()
    assert sum(slept) >= 12
