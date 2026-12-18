import pytest

from agentic.common.llm import LLMUnavailable
from agentic.common.retrieval import Chunk
from agentic.support_agent.models import Draft
from agentic.support_agent.refund_guard import verify_draft
from fakes import FakeLLM

MONTHLY = Chunk("refund_policy#2", "refund_policy.md", "Monthly plans",
                "Monthly subscriptions can be refunded in full if the customer asks within "
                "14 days of the charge. After 14 days, monthly charges are not refundable.")
TIMING = Chunk("refund_policy#6", "refund_policy.md", "Processing time",
               "Approved refunds are returned to the original payment method within 5 to 10 "
               "business days.")
FAQ = Chunk("billing_faq#3", "billing_faq.md", "Invoices", "Invoices are under Settings.")
RETRIEVED = [MONTHLY, TIMING, FAQ]


def draft(text, cites):
    return Draft(reply=text, citations=cites)


def test_grounded_refund_draft_passes():
    d = draft("Monthly plans can be refunded if you ask within 14 days of the charge. "
              "Approved refunds arrive within 5 to 10 business days.",
              ["refund_policy#2", "refund_policy#6"])
    assert verify_draft(d, RETRIEVED).ok


@pytest.mark.parametrize("text", [
    "You can get a refund within 30 days of the charge.",        # wrong number
    "Your refund will arrive within 2 business days.",           # invented timing
    "Refunds over $100 are approved automatically.",             # invented amount
])
def test_invented_numbers_are_blocked(text):
    v = verify_draft(draft(text, ["refund_policy#2", "refund_policy#6"]), RETRIEVED)
    assert not v.ok and any("quantity" in i for i in v.issues)


def test_refund_talk_without_policy_citation_is_blocked():
    v = verify_draft(draft("We will process your refund.", ["billing_faq#3"]), RETRIEVED)
    assert not v.ok and any("cites no refund-policy" in i for i in v.issues)


def test_risky_promise_is_blocked():
    v = verify_draft(draft("We guarantee a refund for you.", ["refund_policy#2"]), RETRIEVED)
    assert not v.ok and any("guarantee" in i for i in v.issues)


def test_made_up_citation_is_blocked():
    v = verify_draft(draft("Invoices are under Settings.", ["kb#99"]), RETRIEVED)
    assert not v.ok


def test_non_refund_draft_needs_no_policy():
    v = verify_draft(draft("Invoices are under Settings.", ["billing_faq#3"]), RETRIEVED)
    assert v.ok and not v.refund_related


def test_llm_judge_can_block_meaning_level_errors():
    judge = FakeLLM(json={"JudgeResult": [{"supported": False,
                                           "unsupported_claims": ["refund is pre-approved"]}]})
    d = draft("Your refund request within 14 days is already approved.", ["refund_policy#2"])
    v = verify_draft(d, RETRIEVED, judge)
    assert not v.ok and "judge" in v.issues[0]


def test_judge_outage_does_not_fail_open_or_closed():
    judge = FakeLLM(json={"JudgeResult": [LLMUnavailable("down")]})
    good = draft("Refunds are possible within 14 days of the charge.", ["refund_policy#2"])
    bad = draft("Refunds are possible within 60 days of the charge.", ["refund_policy#2"])
    assert verify_draft(good, RETRIEVED, judge).ok
    assert not verify_draft(bad, RETRIEVED, judge).ok
