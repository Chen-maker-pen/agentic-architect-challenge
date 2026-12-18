from datetime import datetime, timezone

from agentic.common.llm import OfflineLLM
from agentic.support_agent.escalation import ContactHistory
from agentic.support_agent.graph import SupportAgent, load_emails
from agentic.support_agent.models import Email
from agentic.support_agent.refund_guard import verify_draft
from fakes import FakeLLM

NOW = datetime(2026, 12, 17, 12, tzinfo=timezone.utc)


def email(body, subject="", eid="T1"):
    return Email(id=eid, sender="x@y.example", subject=subject, body=body, received_at=NOW)


def cls(category="Billing", conf=0.9, signals=(), refund=False):
    return {"primary_category": category, "categories": [category], "confidence": conf,
            "summary": "s", "critical_signals": list(signals), "is_refund_request": refund}


def agent(llm):
    return SupportAgent(llm=llm, history=ContactHistory(), use_judge=False)


def test_escalated_email_is_never_drafted():
    llm = FakeLLM(json={"Classification": [cls("Technical")]})
    r = agent(llm).process(email("Our account was hacked and files leaked"))
    assert r.action == "escalated_to_human" and r.priority == "P1"
    assert r.draft is None and llm.called("Draft") == 0


def test_classifier_can_add_but_not_remove_escalation():
    llm = FakeLLM(json={"Classification": [cls("Technical", signals=["data_loss"])]})
    r = agent(llm).process(email("Some of my spreadsheets vanished overnight"))
    assert r.action == "escalated_to_human"
    assert any("detected by classifier" in x for x in r.escalation_reasons)


def test_reflection_loop_fixes_hallucinated_refund():
    bad = {"reply": "You can get a refund within 60 days.", "citations": ["refund_policy#2"]}
    good = {"reply": "Monthly subscriptions can be refunded in full if you ask within 14 days "
                     "of the charge.", "citations": ["refund_policy#2"]}
    llm = FakeLLM(json={"Classification": [cls(refund=True)], "Draft": [bad, good]})
    r = agent(llm).process(email("Can I get a refund for my monthly plan?"))
    assert r.action == "draft_ready" and r.draft_attempts == 2
    # The second prompt contained the checker's feedback.
    draft_prompts = [p for k, p in llm.calls if k == "Draft"]
    assert "REJECTED" in draft_prompts[1] and "60 days" in draft_prompts[1]


def test_persistent_hallucination_falls_back_to_safe_template():
    bad = {"reply": "We guarantee a full refund within 90 days.", "citations": []}
    llm = FakeLLM(json={"Classification": [cls(refund=True)], "Draft": [bad]})
    a = agent(llm)
    r = a.process(email("I want a refund for my monthly plan"))
    assert r.action == "needs_human_review"
    assert "safe_template" in r.used_fallback
    chunks = [c for c in a.retriever.chunks]
    from agentic.support_agent.models import Draft

    assert verify_draft(Draft(reply=r.draft, citations=r.citations), chunks).ok


def test_low_confidence_goes_to_human_review():
    good = {"reply": "Invoices are available under Settings, then Billing, then Invoice "
                     "history.", "citations": ["billing_faq#3"]}
    llm = FakeLLM(json={"Classification": [cls(conf=0.3)], "Draft": [good]})
    r = agent(llm).process(email("hmm invoices?"))
    assert r.action == "needs_human_review"


def test_works_without_llm():
    r = agent(OfflineLLM()).process(email("How do I download invoices?", "Invoices"))
    assert r.action == "draft_ready" and r.category == "Billing"
    assert set(r.used_fallback) == {"classify", "draft"}


def test_unexpected_error_goes_to_human_not_lost():
    llm = FakeLLM(json={"Classification": lambda p: (_ for _ in ()).throw(KeyError("boom"))})
    r = agent(llm).process(email("hello"))
    assert r.action == "needs_human_review" and "pipeline error" in r.escalation_reasons[0]


def test_batch_processes_every_sample_email():
    emails = load_emails()
    results = SupportAgent(llm=OfflineLLM()).process_batch(emails, max_workers=4)
    assert [r.email_id for r in results] == [e.id for e in emails]
    assert all(r.trace_id for r in results)
