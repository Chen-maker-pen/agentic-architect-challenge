"""Process support emails.

    python -m agentic.support_agent --all            # all sample emails
    python -m agentic.support_agent --id E02         # one sample email
    python -m agentic.support_agent --file my.json   # your own emails (same JSON format)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ..common.config import get_settings
from ..common.observability import configure_logging, metrics
from .graph import SupportAgent, load_emails

ICON = {"draft_ready": "DRAFT ", "escalated_to_human": "HUMAN!", "needs_human_review": "REVIEW"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--id", help="process one sample email by id")
    ap.add_argument("--file", type=Path, help="JSON list of emails")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--show-drafts", action="store_true")
    ap.add_argument("--verbose", action="store_true", help="show structured logs")
    ap.add_argument("--out", type=Path, default=Path("runs"), help="audit log folder")
    args = ap.parse_args()

    s = get_settings()
    configure_logging(s.log_level if args.verbose else "WARNING", s.log_format)
    emails = load_emails(args.file) if args.file else load_emails()
    if args.id:
        emails = [e for e in emails if e.id == args.id]
        if not emails:
            ap.error(f"no email with id {args.id}")
    elif not (args.all or args.file):
        ap.error("choose --all, --id or --file")

    agent = SupportAgent()
    print(f"Processing {len(emails)} email(s) with LLM: {agent.llm.name}")
    if agent.llm.name == "gemini" and s.llm_rpm:
        print(f"(paced at {s.llm_rpm} requests/min for the free tier; set LLM_RPM=0 in .env "
              "for a paid key)")
    print()
    results = agent.process_batch(emails, max_workers=args.workers)

    for e, r in zip(emails, results, strict=True):
        print(f"[{ICON[r.action]}] {r.email_id} {r.priority} {r.category or '-':<9} {e.subject}")
        for reason in r.escalation_reasons:
            print(f"           reason: {reason}")
        for issue in r.verification_issues:
            print(f"           check : {issue}")
        if r.used_fallback:
            print(f"           fallback: {', '.join(r.used_fallback)}")
        if r.draft and (args.show_drafts or args.id):
            print("           draft :\n" + "\n".join("             " + ln for ln in r.draft.splitlines()))
            print(f"           cites : {', '.join(r.citations) or '-'}")

    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"support_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    out.write_text("\n".join(r.model_dump_json() for r in results) + "\n", encoding="utf-8")
    print(f"\nAudit log: {out}")
    print("Metrics:", json.dumps(metrics.snapshot()))
    errors = metrics.snapshot()["counters"].get("llm.errors", 0)
    if errors:
        print(f"\nNote: {errors} LLM error(s); emails marked 'fallback' used the offline path. "
              "Re-run with --verbose to see every LLM call and error.")


if __name__ == "__main__":
    main()
