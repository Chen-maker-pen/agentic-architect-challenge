"""Typed data models shared by the support-agent nodes."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

Category = Literal["Billing", "Technical", "Feedback", "Account", "Other"]
CriticalSignal = Literal["data_loss", "service_outage", "security_breach"]
Action = Literal["draft_ready", "escalated_to_human", "needs_human_review"]


class Email(BaseModel):
    id: str
    sender: str
    subject: str = ""
    body: str
    received_at: datetime

    @property
    def text(self) -> str:
        return f"{self.subject}\n{self.body}".strip()


class Classification(BaseModel):
    """Output schema for the classifier LLM call (also used by the fallback)."""

    primary_category: Category
    categories: list[Category] = Field(
        default_factory=list, description="All categories that apply (multi-label)")
    confidence: float = Field(ge=0, le=1)
    summary: str = Field(description="One sentence summary of what the customer wants")
    critical_signals: list[CriticalSignal] = Field(
        default_factory=list,
        description="data_loss / service_outage / security_breach if the email describes one")
    is_refund_request: bool = False


class Draft(BaseModel):
    """Output schema for the drafting LLM call."""

    reply: str
    citations: list[str] = Field(default_factory=list,
                                 description="Ids of the knowledge-base passages used, e.g. refund_policy#2")


class Verification(BaseModel):
    ok: bool
    issues: list[str] = Field(default_factory=list)
    refund_related: bool = False


class ProcessingResult(BaseModel):
    """What the pipeline returns for each email (and writes to the audit log)."""

    email_id: str
    action: Action
    priority: Literal["P1", "P2", "P3"]
    category: Category | None = None
    categories: list[Category] = Field(default_factory=list)
    escalation_reasons: list[str] = Field(default_factory=list)
    summary: str = ""
    draft: str | None = None
    citations: list[str] = Field(default_factory=list)
    verification_issues: list[str] = Field(default_factory=list)
    draft_attempts: int = 0
    used_fallback: list[str] = Field(default_factory=list)
    trace_id: str = ""
    duration_ms: float = 0.0
