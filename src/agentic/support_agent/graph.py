"""The support-email agent as a LangGraph state machine.

::

    rule_check -> classify --(escalate)--> handoff_to_human -> END
                     |
                     +--(else)--> retrieve -> draft -> verify --(ok)--> finalize -> END
                                                               ^          |
                                                               +--(issues, attempts left)
                                                                          |
                                                                 (still failing) -> safe_fallback -> END

Key decisions
* Escalation rules run first and are deterministic (see escalation.py). The
  classifier can add critical signals but never remove one.
* An escalated email is NEVER drafted: the human gets a structured hand-off.
* Drafts are grounded in retrieved KB passages and must pass the refund guard.
  Failed checks are fed back to the drafter (reflection) up to MAX_DRAFT_ATTEMPTS;
  after that a verbatim-policy template is used and a human reviews it.
* Low classifier confidence also goes to a human instead of guessing.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from ..common.llm import LLMClient, build_llm
from ..common.observability import get_logger, log_event, metrics, new_trace_id, span
from ..common.retrieval import BM25Retriever, Chunk, ScoredChunk
from .classifier import classify
from .drafting import draft_reply, template_reply
from .escalation import ContactHistory, evaluate_rules
from .models import Classification, Draft, Email, ProcessingResult, Verification
from .refund_guard import POLICY_SOURCE, verify_draft

log = get_logger("support")

DATA_DIR = Path(__file__).parent / "data"
MAX_DRAFT_ATTEMPTS = 2
MIN_CONFIDENCE = 0.5


class SupportState(TypedDict, total=False):
    email: Email
    contacts_in_window: int
    escalation_reasons: list[str]
    classification: Classification
    hits: list[ScoredChunk]
    draft: Draft
    verification: Verification
    attempts: int
    fallbacks: list[str]
    result: ProcessingResult


class SupportAgent:
    def __init__(self, llm: LLMClient | None = None, kb_dir: Path = DATA_DIR / "kb",
                 history: ContactHistory | None = None, use_judge: bool = True) -> None:
        self.llm = llm or build_llm()
        kb_files = [p for p in kb_dir.iterdir() if p.suffix.lower() in {".md", ".txt", ".pdf"}]
        self.retriever = BM25Retriever.from_paths(kb_files)
        self.history = history or ContactHistory.from_json(DATA_DIR / "contact_history.json")
        self.use_judge = use_judge
        self.graph = self._build().compile()

    # ------------------------------------------------------------------ nodes
    def _rule_check(self, state: SupportState) -> dict[str, Any]:
        rules = evaluate_rules(state["email"], self.history)
        if rules.escalate:
            log_event(log, "rules.escalate", reasons=rules.reasons)
        return {"escalation_reasons": rules.reasons,
                "contacts_in_window": rules.contacts_in_window,
                "attempts": 0, "fallbacks": []}

    def _classify(self, state: SupportState) -> dict[str, Any]:
        cls, fb = classify(state["email"], self.llm)
        reasons = list(state["escalation_reasons"])
        already = {r.split(":")[0] for r in reasons}
        # The LLM may add critical signals the regexes missed, never remove them.
        for sig in cls.critical_signals:
            if sig not in already:
                reasons.append(f"{sig}: detected by classifier")
        log_event(log, "classified", category=cls.primary_category, confidence=cls.confidence)
        return {"classification": cls, "escalation_reasons": reasons,
                "fallbacks": state["fallbacks"] + (["classify"] if fb else [])}

    def _retrieve(self, state: SupportState) -> dict[str, Any]:
        email, cls = state["email"], state["classification"]
        hits = self.retriever.search(f"{email.subject} {email.body} {cls.primary_category}", k=4)
        # Refund questions always get the policy in context, so the drafter never
        # has to "remember" policy terms.
        if cls.is_refund_request or "refund" in email.text.lower():
            policy_hits = [h for h in self.retriever.search(f"refund {email.body}", k=8)
                           if h.chunk.source == POLICY_SOURCE][:3]
            seen = {h.chunk.id for h in hits}
            hits = hits + [h for h in policy_hits if h.chunk.id not in seen]
        log_event(log, "retrieved", ids=[h.chunk.id for h in hits])
        return {"hits": hits}

    def _draft(self, state: SupportState) -> dict[str, Any]:
        feedback = state["verification"].issues if state.get("verification") else None
        draft, fb = draft_reply(state["email"], state["classification"], state["hits"],
                                self.llm, feedback)
        metrics.incr("support.drafts")
        return {"draft": draft, "attempts": state["attempts"] + 1,
                "fallbacks": state["fallbacks"] + (["draft"] if fb else [])}

    def _verify(self, state: SupportState) -> dict[str, Any]:
        v = verify_draft(state["draft"], [h.chunk for h in state["hits"]],
                         self.llm if self.use_judge else None)
        log_event(log, "verified", ok=v.ok, issues=len(v.issues), refund=v.refund_related)
        return {"verification": v}

    def _handoff(self, state: SupportState) -> dict[str, Any]:
        metrics.incr("support.escalated")
        return {"result": self._result(state, "escalated_to_human", "P1")}

    def _finalize(self, state: SupportState) -> dict[str, Any]:
        cls = state["classification"]
        if cls.confidence < MIN_CONFIDENCE:
            metrics.incr("support.low_confidence")
            return {"result": self._result(state, "needs_human_review", "P3",
                                           extra=["low classification confidence"])}
        metrics.incr("support.draft_ready")
        return {"result": self._result(state, "draft_ready", "P3")}

    def _safe_fallback(self, state: SupportState) -> dict[str, Any]:
        """Verification kept failing: replace the draft with a verbatim-policy template
        and send it to a human for review."""
        metrics.incr("support.safe_fallback")
        policy_hits = [h for h in state["hits"] if h.chunk.source == POLICY_SOURCE] or state["hits"]
        safe = template_reply(state["email"], policy_hits)
        fallbacks = state["fallbacks"] + ["safe_template"]
        final_state: SupportState = {**state, "draft": safe, "fallbacks": fallbacks}
        return {"draft": safe, "fallbacks": fallbacks,
                "result": self._result(final_state, "needs_human_review", "P2",
                                       extra=["draft failed refund-policy verification"])}

    # ------------------------------------------------------------------ routing
    @staticmethod
    def _route_after_classify(state: SupportState) -> str:
        return "handoff_to_human" if state["escalation_reasons"] else "retrieve"

    @staticmethod
    def _route_after_verify(state: SupportState) -> str:
        if state["verification"].ok:
            return "finalize"
        if state["attempts"] < MAX_DRAFT_ATTEMPTS:
            metrics.incr("support.redraft")
            return "draft"
        return "safe_fallback"

    def _build(self) -> StateGraph:
        g = StateGraph(SupportState)
        g.add_node("rule_check", self._rule_check)
        g.add_node("classify", self._classify)
        g.add_node("handoff_to_human", self._handoff)
        g.add_node("retrieve", self._retrieve)
        g.add_node("draft", self._draft)
        g.add_node("verify", self._verify)
        g.add_node("finalize", self._finalize)
        g.add_node("safe_fallback", self._safe_fallback)
        g.add_edge(START, "rule_check")
        g.add_edge("rule_check", "classify")
        g.add_conditional_edges("classify", self._route_after_classify,
                                ["handoff_to_human", "retrieve"])
        g.add_edge("retrieve", "draft")
        g.add_edge("draft", "verify")
        g.add_conditional_edges("verify", self._route_after_verify,
                                ["finalize", "draft", "safe_fallback"])
        g.add_edge("handoff_to_human", END)
        g.add_edge("finalize", END)
        g.add_edge("safe_fallback", END)
        return g

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _result(state: SupportState, action: str, priority: str,
                extra: list[str] | None = None) -> ProcessingResult:
        cls = state.get("classification")
        draft = state.get("draft") if action != "escalated_to_human" else None
        v = state.get("verification")
        return ProcessingResult(
            email_id=state["email"].id,
            action=action,
            priority=priority,
            category=cls.primary_category if cls else None,
            categories=cls.categories if cls else [],
            escalation_reasons=state.get("escalation_reasons", []) + (extra or []),
            summary=cls.summary if cls else "",
            draft=draft.reply if draft else None,
            citations=draft.citations if draft else [],
            verification_issues=v.issues if v else [],
            draft_attempts=state.get("attempts", 0),
            used_fallback=state.get("fallbacks", []),
        )

    # ------------------------------------------------------------------ public API
    def process(self, email: Email) -> ProcessingResult:
        trace = new_trace_id(f"{email.id}-")
        start = time.perf_counter()
        try:
            with span(log, "support.process", email=email.id):
                final = self.graph.invoke({"email": email}, config={"recursion_limit": 25})
            result: ProcessingResult = final["result"]
        except Exception as exc:  # never lose an email: anything unexpected goes to a human
            metrics.incr("support.pipeline_error")
            log_event(log, "process.failed", error=f"{type(exc).__name__}: {exc}")
            result = ProcessingResult(email_id=email.id, action="needs_human_review",
                                      priority="P2", escalation_reasons=[
                                          f"pipeline error: {type(exc).__name__}"])
        result.trace_id = trace
        result.duration_ms = round((time.perf_counter() - start) * 1000, 1)
        log_event(log, "processed", action=result.action, ms=result.duration_ms)
        return result

    def process_batch(self, emails: list[Email], max_workers: int = 4) -> list[ProcessingResult]:
        """Process emails concurrently. Each email is isolated: one failure cannot
        stop the batch. The LLM client's retry/circuit-breaker/rate-limit logic
        protects the provider under load."""
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            return list(pool.map(self.process, emails))


def load_emails(path: Path = DATA_DIR / "sample_emails.json") -> list[Email]:
    return [Email.model_validate(e) for e in json.loads(path.read_text(encoding="utf-8"))]


__all__ = ["SupportAgent", "load_emails", "Chunk"]
