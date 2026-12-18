"""Hallucination guardrail for refund statements.

A draft passes only if every refund-related statement is backed by the refund
policy. Layered checks, cheapest and most reliable first:

1. Citation integrity: cited ids must be passages that were actually retrieved.
2. A refund-related draft must cite at least one refund-policy passage.
3. Numbers: every quantity (days, %, $, business days, months) in a refund sentence
   must appear in the cited policy text. This catches "30 days" vs "14 days".
4. Risky promises ("guarantee", "no questions asked", "full refund", ...) must be
   written in the cited policy text, otherwise they are invented.
5. Optional LLM judge: checks the remaining sentences for unsupported claims
   (meaning-level errors the rules cannot see). Skipped if the LLM is unavailable;
   checks 1-4 still apply, so the guard never fails open.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from ..common.llm import LLMClient, LLMError
from ..common.observability import get_logger, log_event, metrics
from ..common.retrieval import Chunk
from ..common.text import split_sentences
from .models import Draft, Verification

log = get_logger("support.refund_guard")

POLICY_SOURCE = "refund_policy.md"
REFUND_TERMS = re.compile(
    r"\b(refund\w*|reimburs\w*|money back|chargeback|prorat\w*|service credit\w*|"
    r"credit(?:ed)? (?:back|to your))\b", re.IGNORECASE)
QUANTITY = re.compile(
    r"(\$\s?\d[\d,]*(?:\.\d+)?|\d+(?:\.\d+)?\s?%|\d+(?:\s?(?:to|-|–)\s?\d+)?\s?"
    r"(?:business days?|working days?|days?|weeks?|months?|years?|hours?))", re.IGNORECASE)
RISKY_PROMISES = ["guarantee", "no questions asked", "full refund", "refunded in full",
                  "immediately", "instant", "100%", "always", "any time", "anytime"]


class JudgeResult(BaseModel):
    supported: bool
    unsupported_claims: list[str] = Field(default_factory=list)


JUDGE_SYSTEM = """You are a strict compliance checker. Given a REFUND POLICY and a DRAFT
reply, list every statement in the draft about refunds, credits, cancellations or money
that is NOT directly supported by the policy (wrong numbers, extra conditions, promises of
approval, invented exceptions). If all such statements are supported, return supported=true."""


def _norm(q: str) -> str:
    q = q.lower().replace(",", "").replace("–", "-").replace(" to ", "-")
    q = re.sub(r"\s+", " ", q).strip()
    return re.sub(r"(\D)s$", r"\1", q)  # "days" -> "day"


def is_refund_related(text: str) -> bool:
    return bool(REFUND_TERMS.search(text))


def verify_draft(draft: Draft, retrieved: list[Chunk], llm: LLMClient | None = None) -> Verification:
    issues: list[str] = []
    by_id = {c.id: c for c in retrieved}

    unknown = [c for c in draft.citations if c not in by_id]
    if unknown:
        issues.append(f"cites passages that were not retrieved: {unknown}")

    refund_related = is_refund_related(draft.reply)
    if not refund_related:
        return Verification(ok=not issues, issues=issues, refund_related=False)

    policy = [by_id[c] for c in draft.citations if c in by_id and by_id[c].source == POLICY_SOURCE]
    if not policy:
        issues.append("mentions refunds/credits but cites no refund-policy passage")
    policy_text = " ".join(c.text for c in policy).lower()
    policy_qty = {_norm(q) for q in QUANTITY.findall(policy_text)}

    for sent in split_sentences(draft.reply):
        if not REFUND_TERMS.search(sent):
            continue
        for q in QUANTITY.findall(sent):
            if _norm(q) not in policy_qty:
                issues.append(f"quantity '{q.strip()}' is not in the cited refund policy: "
                              f"\"{sent.strip()[:120]}\"")
    for phrase in RISKY_PROMISES:
        if re.search(rf"\b{re.escape(phrase)}", draft.reply, re.IGNORECASE) \
                and phrase not in policy_text:
            issues.append(f"promise '{phrase}' is not in the cited refund policy")

    if not issues and llm is not None and policy:
        try:
            verdict = llm.generate_json(
                f"REFUND POLICY:\n{policy_text}\n\nDRAFT:\n{draft.reply}",
                JudgeResult, system=JUDGE_SYSTEM)
            if not verdict.supported:
                issues.extend(f"judge: unsupported claim: {c}" for c in verdict.unsupported_claims
                              or ["(unspecified)"])
        except LLMError as exc:
            metrics.incr("support.judge_skipped")
            log_event(log, "judge.skipped", reason=str(exc)[:120])

    if issues:
        metrics.incr("support.refund_guard_blocked")
    return Verification(ok=not issues, issues=issues, refund_related=True)
