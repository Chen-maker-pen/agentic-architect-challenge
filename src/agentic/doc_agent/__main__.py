"""Chat with the document agent.

    python -m agentic.doc_agent            # interactive
    python -m agentic.doc_agent --demo     # scripted conversation (memory + tool use)
"""

from __future__ import annotations

import argparse
import json
import uuid

from ..common.config import get_settings
from ..common.observability import configure_logging, metrics
from .agent import DocAgent

DEMO = [
    "Hi, my name is Tay.",
    "What does the Pro plan include?",
    "How much would the Pro plan cost per year for 15 users if we pay annually?",
    "What is 12 * 15 * 12 * 0.85?",
    "How long are deleted files kept?",
    "Do you remember my name?",
]


def _print_reply(reply, debug: bool) -> None:
    print(f"agent> {reply.answer}")
    if debug:
        for c in reply.tool_calls:
            print(f"   [tool] {c['tool']}({c['input']}) -> {c['output']}")
            if c.get("why"):
                print(f"          why: {c['why']}")
        print(f"   [sources] {', '.join(reply.sources) or '-'}   [trace] {reply.trace_id}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--demo", action="store_true", help="run a scripted conversation")
    ap.add_argument("--quiet", action="store_true", help="hide tool calls and sources")
    ap.add_argument("--verbose", action="store_true", help="show structured logs")
    args = ap.parse_args()

    s = get_settings()
    configure_logging(s.log_level if args.verbose else "WARNING", s.log_format)
    agent = DocAgent()
    thread = uuid.uuid4().hex[:8]
    print(f"Nimbus Drive document agent  (LLM: {agent.llm.name}; type /quit to exit, /reset)")

    if args.demo:
        for q in DEMO:
            print(f"\nyou> {q}")
            _print_reply(agent.ask(q, thread), debug=not args.quiet)
        print("\nmetrics:", json.dumps(metrics.snapshot()))
        return

    while True:
        try:
            q = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if q.lower() in {"/quit", "/exit", "quit", "exit"}:
            break
        if q == "/reset":
            thread = uuid.uuid4().hex[:8]
            print("(new conversation)")
            continue
        if q:
            _print_reply(agent.ask(q, thread), debug=not args.quiet)


if __name__ == "__main__":
    main()
