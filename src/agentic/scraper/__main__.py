"""Summarise a web page (or a local .html file) concisely.

    python -m agentic.scraper https://example.com/article --max-words 120
    python -m agentic.scraper tests/fixtures/long_article.html
    python -m agentic.scraper tests/fixtures/long_article.html --compare   # naive vs fixed
"""

from __future__ import annotations

import argparse
import json
import sys

from bs4 import BeautifulSoup

from ..common.config import get_settings
from ..common.observability import configure_logging, metrics
from ..common.text import estimate_tokens
from .extractor import extract_main_text
from .fetcher import Fetcher, FetchError
from .pipeline import scrape_and_summarize


def compare(url: str) -> None:
    """Show why the original script struggles: how much text each approach sends to the LLM."""
    html = Fetcher().fetch(url).html
    naive = BeautifulSoup(html, "html.parser").get_text()
    fixed = extract_main_text(html).text
    print(f"{'':28}{'naive get_text()':>18}{'fixed extractor':>18}")
    print(f"{'characters':28}{len(naive):>18,}{len(fixed):>18,}")
    print(f"{'estimated tokens':28}{estimate_tokens(naive):>18,}{estimate_tokens(fixed):>18,}")
    print(f"{'LLM calls (2.5k tok chunks)':28}{'1 (all at once)':>18}"
          f"{max(1, -(-estimate_tokens(fixed) // 2500)) + 1:>18}")
    noise = [w for w in ("cookie", "subscribe", "function(", "var ", "©") if w in naive.lower()]
    print(f"{'noise markers present':28}{', '.join(noise) or '-':>18}{'-':>18}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("url")
    ap.add_argument("--max-words", type=int, default=150)
    ap.add_argument("--max-points", type=int, default=5)
    ap.add_argument("--render-js", choices=["auto", "always", "never"], default="auto")
    ap.add_argument("--compare", action="store_true", help="show naive vs fixed extraction first")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    s = get_settings()
    configure_logging(s.log_level if args.verbose else "WARNING", s.log_format)
    try:
        if args.compare:
            compare(args.url)
        out = scrape_and_summarize(args.url, max_words=args.max_words,
                                   max_points=args.max_points, render_js=args.render_js)
    except (FetchError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)

    r = out.result
    if args.json:
        print(json.dumps({"url": out.url, "title": out.title, "summary": r.summary.model_dump(),
                          "words": r.summary.words, "chunks": r.chunks,
                          "guardrail": r.guardrail.__dict__, "warnings": r.warnings,
                          "trace_id": out.trace_id}, indent=2))
        return
    print(f"# {out.title or out.url}\n")
    print(r.summary.render())
    print(f"\n[{r.summary.words} words | {r.input_tokens_est:,} input tokens est. | "
          f"{r.chunks} chunk(s) | reduce rounds {r.reduce_rounds} | "
          f"extraction: {out.extraction.method}{' + JS render' if out.rendered_js else ''}"
          f"{' | extractive fallback' if r.used_fallback else ''}]")
    g = r.guardrail
    print(f"[guardrail: {'passed' if g.passed_first_check else 'repaired'}; rewrites "
          f"{g.rewrite_attempts}; hard fixes {len(g.hard_fixes)}]")
    for w in r.warnings:
        print(f"[warning] {w}")
    if args.verbose:
        print("metrics:", json.dumps(metrics.snapshot()))


if __name__ == "__main__":
    main()
