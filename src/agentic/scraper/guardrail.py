"""Conciseness (and basic faithfulness) guardrail for summaries. Fixes PROBLEM 5.

``check`` finds violations; ``enforce`` repairs them:
  1. ask the model to rewrite, quoting the exact violations (max ``rewrite_attempts``);
  2. if it still fails (or no LLM), apply deterministic fixes: drop extra bullets,
     drop bullets with numbers that are not in the source, truncate at a sentence
     boundary.
The guarantee: what leaves ``enforce`` ALWAYS satisfies the word and bullet limits.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from ..common.llm import LLMClient, LLMError
from ..common.observability import get_logger, log_event, metrics
from ..common.text import truncate_words, word_count

log = get_logger("scraper.guardrail")

FILLER = re.compile(r"\b(as an ai|in this (?:article|text|page|document)|this (?:article|text|"
                    r"page) (?:discusses|talks about|is about)|in conclusion|overall,)\b",
                    re.IGNORECASE)
NUMBER = re.compile(r"\d[\d,.]*")


class Summary(BaseModel):
    tldr: str = Field(description="One or two sentence overview")
    key_points: list[str] = Field(default_factory=list, description="Short bullet points")

    def render(self) -> str:
        return self.tldr + ("\n" + "\n".join(f"- {p}" for p in self.key_points)
                            if self.key_points else "")

    @property
    def words(self) -> int:
        return word_count(self.tldr) + sum(word_count(p) for p in self.key_points)


@dataclass
class GuardrailReport:
    passed_first_check: bool
    rewrite_attempts: int = 0
    violations_seen: list[str] = field(default_factory=list)
    hard_fixes: list[str] = field(default_factory=list)


@dataclass
class SummaryGuardrail:
    max_words: int = 150
    max_points: int = 5
    max_point_words: int = 30
    rewrite_attempts: int = 2

    def check(self, s: Summary, source: str) -> list[str]:
        v: list[str] = []
        if not s.tldr.strip():
            v.append("tldr is empty")
        if s.words > self.max_words:
            v.append(f"summary has {s.words} words; the limit is {self.max_words}")
        if len(s.key_points) > self.max_points:
            v.append(f"{len(s.key_points)} key points; the limit is {self.max_points}")
        for p in s.key_points:
            if word_count(p) > self.max_point_words:
                v.append(f"key point over {self.max_point_words} words: '{p[:50]}...'")
        norm = [" ".join(p.lower().split()) for p in s.key_points]
        if len(set(norm)) < len(norm) or any(n == " ".join(s.tldr.lower().split()) for n in norm):
            v.append("key points repeat each other or the tl;dr")
        if FILLER.search(s.render()):
            v.append("contains filler phrases (e.g. 'this article discusses'); state facts directly")
        src_numbers = {n.strip(".,") for n in NUMBER.findall(source)}
        for n in {n.strip(".,") for n in NUMBER.findall(s.render())}:
            if n and n not in src_numbers:
                v.append(f"number '{n}' does not appear in the source (possible hallucination)")
        return v

    def enforce(self, s: Summary, source: str, llm: LLMClient | None) -> tuple[Summary, GuardrailReport]:
        violations = self.check(s, source)
        report = GuardrailReport(passed_first_check=not violations)
        attempts = 0
        tries = 0
        while violations and llm is not None and tries < self.rewrite_attempts:
            tries += 1
            report.violations_seen.extend(violations)
            log_event(log, "guardrail.rewrite", attempt=tries, violations=violations)
            try:
                s = llm.generate_json(
                    "Rewrite this summary so it fixes ALL listed problems. Keep only the most "
                    "important facts.\n\nPROBLEMS:\n- " + "\n- ".join(violations)
                    + f"\n\nLIMITS: at most {self.max_words} words in total, at most "
                    f"{self.max_points} key points of at most {self.max_point_words} words."
                    f"\n\nSUMMARY:\n{s.model_dump_json()}",
                    Summary, system="You edit summaries to be concise and faithful.")
            except LLMError:
                break
            attempts += 1
            metrics.incr("guardrail.rewrite")
            violations = self.check(s, source)
        report.rewrite_attempts = attempts
        if violations:
            report.violations_seen.extend(violations)
            s = self._hard_fix(s, source, report)
        report.violations_seen = list(dict.fromkeys(report.violations_seen))
        return s, report

    def _hard_fix(self, s: Summary, source: str, report: GuardrailReport) -> Summary:
        metrics.incr("guardrail.hard_fix")
        src_numbers = {n.strip(".,") for n in NUMBER.findall(source)}
        points: list[str] = []
        seen = {" ".join(s.tldr.lower().split())}
        for p in s.key_points:
            key = " ".join(p.lower().split())
            if key in seen:
                report.hard_fixes.append("dropped duplicate point")
                continue
            seen.add(key)
            nums = {n.strip(".,") for n in NUMBER.findall(p)}
            if nums - src_numbers:
                report.hard_fixes.append(f"dropped point with unsupported number: '{p[:40]}'")
                continue
            points.append(truncate_words(p, self.max_point_words))
        if len(points) > self.max_points:
            report.hard_fixes.append(f"kept first {self.max_points} of {len(points)} points")
            points = points[: self.max_points]
        tldr = FILLER.sub("", s.tldr).strip(" ,") or s.tldr
        # Spend the word budget on the tl;dr first, then bullets until the budget runs out.
        tldr = truncate_words(tldr, max(20, self.max_words // 3))
        budget = self.max_words - word_count(tldr)
        kept = []
        for p in points:
            if word_count(p) <= budget:
                kept.append(p)
                budget -= word_count(p)
        if len(kept) < len(points):
            report.hard_fixes.append(f"dropped {len(points) - len(kept)} point(s) to fit word limit")
        out = Summary(tldr=tldr, key_points=kept)
        assert out.words <= self.max_words and len(out.key_points) <= self.max_points
        return out
