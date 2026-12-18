"""A scripted stand-in for the LLM so agent logic can be tested deterministically."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from agentic.common.llm import LLMUnavailable

Response = Any  # dict for JSON, str for text, an Exception to raise, or a callable(prompt)


class FakeLLM:
    name = "fake"

    def __init__(self, json: dict[str, list[Response] | Callable[[str], Response]] | None = None,
                 text: list[Response] | Callable[[str], Response] | None = None) -> None:
        self.json = json or {}
        self.text = text
        self.calls: list[tuple[str, str]] = []

    @staticmethod
    def _next(src: list[Response] | Callable[[str], Response] | None, prompt: str) -> Response:
        if src is None:
            raise LLMUnavailable("no scripted response")
        if callable(src):
            return src(prompt)
        if not src:
            raise LLMUnavailable("scripted responses exhausted")
        return src.pop(0) if len(src) > 1 else src[0]

    def generate_json(self, prompt: str, schema, **_: object):
        self.calls.append((schema.__name__, prompt))
        r = self._next(self.json.get(schema.__name__), prompt)
        if isinstance(r, Exception):
            raise r
        return r if isinstance(r, schema) else schema.model_validate(r)

    def generate(self, prompt: str, **_: object) -> str:
        self.calls.append(("text", prompt))
        r = self._next(self.text, prompt)
        if isinstance(r, Exception):
            raise r
        return r

    def called(self, kind: str) -> int:
        return sum(1 for k, _ in self.calls if k == kind)
