"""Offline evaluation of the support agent on the labelled sample emails.

Reports category accuracy, escalation precision/recall and whether every
refund draft passed the refund guard. Exits with code 1 if escalation recall is
below 100%: missing a critical email is the one failure we never accept, so CI
blocks any change that causes it.

    python -m agentic.support_agent.evaluate
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ..common.config import get_settings
from ..common.observability import configure_logging, metrics
from .graph import DATA_DIR, SupportAgent
from .refund_guard import is_refund_related


def run(path: Path = DATA_DIR / "sample_emails.json") -> dict[str, float]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    from .models import Email

    emails = [Email.model_validate(e) for e in raw]
    agent = SupportAgent()
    results = agent.process_batch(emails)

    correct_cat = tp = fp = fn = 0
    refund_drafts = refund_ok = 0
    rows = []
    for item, res in zip(raw, results, strict=True):
        escalated = res.action == "escalated_to_human"
        cat_ok = res.category == item["expected_category"]
        correct_cat += cat_ok
        tp += escalated and item["expected_escalate"]
        fp += escalated and not item["expected_escalate"]
        fn += (not escalated) and item["expected_escalate"]
        if res.draft and is_refund_related(res.draft):
            refund_drafts += 1
            refund_ok += res.action == "draft_ready" and not res.verification_issues
        rows.append((item["id"], item["expected_category"], res.category, cat_ok,
                     item["expected_escalate"], escalated))

    n = len(raw)
    report = {
        "emails": n,
        "category_accuracy": round(correct_cat / n, 3),
        "escalation_precision": round(tp / (tp + fp), 3) if tp + fp else 1.0,
        "escalation_recall": round(tp / (tp + fn), 3) if tp + fn else 1.0,
        "refund_drafts_verified": f"{refund_ok}/{refund_drafts}",
    }
    print(f"{'id':<5}{'expected':<11}{'got':<11}{'cat':<5}{'esc exp/got'}")
    for rid, exp, got, ok, ee, eg in rows:
        print(f"{rid:<5}{exp:<11}{got or '-':<11}{'ok' if ok else 'XX':<5}{ee!s:>5}/{eg!s:<5}"
              f"{'' if ee == eg else '  <-- mismatch'}")
    print("\n" + json.dumps(report, indent=2))
    print("metrics:", json.dumps(metrics.snapshot()["counters"]))
    return report


def main() -> None:
    s = get_settings()
    configure_logging("WARNING", s.log_format)
    report = run()
    if report["escalation_recall"] < 1.0:
        print("FAIL: a critical email was not escalated", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
