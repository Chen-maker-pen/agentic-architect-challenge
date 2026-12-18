"""Fetch -> extract -> (render JS if needed) -> summarise -> guardrail."""

from __future__ import annotations

from dataclasses import dataclass

from ..common.llm import LLMClient, build_llm
from ..common.observability import get_logger, log_event, new_trace_id, span
from .extractor import Extracted, extract_main_text
from .fetcher import Fetcher, FetchError, looks_like_js_shell
from .guardrail import SummaryGuardrail
from .summarizer import Summarizer, SummaryResult

log = get_logger("scraper")


@dataclass
class PageSummary:
    url: str
    title: str
    extraction: Extracted
    rendered_js: bool
    result: SummaryResult
    trace_id: str


def scrape_and_summarize(url: str, *, llm: LLMClient | None = None, max_words: int = 150,
                         max_points: int = 5, render_js: str = "auto",
                         fetcher: Fetcher | None = None) -> PageSummary:
    """render_js: "auto" (only for JavaScript shells), "always" or "never"."""
    trace = new_trace_id("scrape-")
    fetcher = fetcher or Fetcher()
    llm = llm or build_llm()
    with span(log, "scrape", url=url):
        page = fetcher.render(url) if render_js == "always" else fetcher.fetch(url)
        ext = extract_main_text(page.html)
        if render_js == "auto" and not page.rendered and looks_like_js_shell(page.html, ext.word_count):
            log_event(log, "scrape.js_shell_detected", words=ext.word_count)
            try:
                page = fetcher.render(url)
                ext = extract_main_text(page.html)
            except FetchError as exc:
                raise FetchError(f"{url} is a JavaScript app with no static content. {exc}") from exc
        if ext.word_count < 20:
            raise FetchError(f"could not find readable content on {url} "
                             f"({ext.word_count} words extracted)")
        summarizer = Summarizer(llm, SummaryGuardrail(max_words=max_words, max_points=max_points))
        result = summarizer.summarize(ext.text, ext.title)
    return PageSummary(url, ext.title, ext, page.rendered, result, trace)
