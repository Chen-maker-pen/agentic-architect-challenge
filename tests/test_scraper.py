import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from agentic.common.llm import LLMUnavailable, OfflineLLM
from agentic.common.text import estimate_tokens
from agentic.scraper.extractor import extract_main_text
from agentic.scraper.fetcher import Fetcher, FetchError, looks_like_js_shell
from agentic.scraper.guardrail import Summary, SummaryGuardrail
from agentic.scraper.pipeline import scrape_and_summarize
from agentic.scraper.summarizer import Summarizer, chunk_text
from conftest import FIXTURES
from fakes import FakeLLM

LONG = (FIXTURES / "long_article.html").read_text()
SPA = (FIXTURES / "spa_shell.html").read_text()


def test_extractor_keeps_article_and_drops_noise():
    ex = extract_main_text(LONG)
    assert ex.title == "The Quiet Rise of Grid Batteries" and ex.method == "article"
    for noise in ("cookies", "BUY NOW", "Celebrity news", "newsletter", "All rights reserved",
                  "analytics", "recommended-item"):
        assert noise not in ex.text
    assert "4,200 megawatts" in ex.text


def test_js_shell_detection():
    assert looks_like_js_shell(SPA, extract_main_text(SPA).word_count)
    assert not looks_like_js_shell(LONG, extract_main_text(LONG).word_count)


def test_chunks_respect_token_budget():
    text = extract_main_text(LONG).text
    chunks = chunk_text(text, 1000)
    assert len(chunks) > 5 and all(estimate_tokens(c) <= 1000 for c in chunks)
    giant = "word " * 5000  # one paragraph, no sentence breaks
    assert all(estimate_tokens(c) <= 500 for c in chunk_text(giant, 500))


def test_map_reduce_on_long_page():
    llm = FakeLLM(text=lambda p: "- Grid batteries grew quickly.",
                  json={"Summary": [{"tldr": "Grid batteries are growing fast.",
                                     "key_points": ["Prices fell 20 percent."]}]})
    text = extract_main_text(LONG).text
    r = Summarizer(llm, chunk_tokens=2000).summarize(text, "t")
    assert r.chunks == len(chunk_text(text, 2000)) > 1
    assert llm.called("text") == r.chunks and llm.called("Summary") == 1
    assert r.guardrail.passed_first_check and not r.used_fallback


def test_guardrail_asks_model_to_rewrite_long_summary():
    long = Summary(tldr="word " * 200, key_points=[])
    fixed = {"tldr": "Short and faithful.", "key_points": ["One point."]}
    llm = FakeLLM(json={"Summary": [fixed]})
    out, rep = SummaryGuardrail(max_words=50).enforce(long, "source", llm)
    assert out.words <= 50 and rep.rewrite_attempts == 1 and not rep.passed_first_check


def test_guardrail_hard_limits_when_llm_unavailable():
    s = Summary(tldr="This article discusses batteries. " * 20,
                key_points=[f"Point number {i} about storage growth." for i in range(9)])
    out, rep = SummaryGuardrail(max_words=60, max_points=4).enforce(s, "source", OfflineLLM())
    assert out.words <= 60 and len(out.key_points) <= 4 and rep.hard_fixes


def test_guardrail_drops_hallucinated_numbers():
    s = Summary(tldr="Batteries grew.", key_points=["Installed 4,200 MW.", "Prices fell 87%."])
    g = SummaryGuardrail()
    assert any("87" in v for v in g.check(s, "the region installed 4,200 MW"))
    out, _ = g.enforce(s, "the region installed 4,200 MW", FakeLLM(json={
        "Summary": [LLMUnavailable("down")]}))
    assert out.key_points == ["Installed 4,200 MW."]


@pytest.mark.parametrize("n_words,n_points", [(10, 0), (500, 2), (40, 30), (300, 12)])
def test_guardrail_output_always_within_limits(n_words, n_points):
    s = Summary(tldr="alpha " * n_words, key_points=["beta gamma " * 8] * n_points)
    out, _ = SummaryGuardrail(max_words=80, max_points=5).enforce(s, "", OfflineLLM())
    assert out.words <= 80 and len(out.key_points) <= 5


def test_pipeline_end_to_end_offline():
    out = scrape_and_summarize(str(FIXTURES / "long_article.html"), llm=OfflineLLM(),
                               max_words=100)
    assert out.result.summary.words <= 100 and out.result.chunks > 1
    assert out.result.used_fallback


def test_pipeline_reports_js_page_clearly():
    with pytest.raises(FetchError, match="JavaScript"):
        scrape_and_summarize(str(FIXTURES / "spa_shell.html"), llm=OfflineLLM())


# --- real HTTP behaviour against a local server ---------------------------------
class _Handler(BaseHTTPRequestHandler):
    hits = {"flaky": 0}

    def do_GET(self):  # noqa: N802
        if self.path == "/flaky":
            _Handler.hits["flaky"] += 1
            if _Handler.hits["flaky"] < 3:
                self.send_response(503)
                self.send_header("Retry-After", "0")
                self.end_headers()
                return
        if self.path == "/pdf":
            self.send_response(200)
            self.send_header("Content-Type", "application/pdf")
            self.end_headers()
            self.wfile.write(b"%PDF")
            return
        if self.path == "/missing":
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"<html><body><article><p>ok</p></article></body></html>")

    def log_message(self, *a):
        pass


@pytest.fixture(scope="module")
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_fetch_retries_on_503(server):
    r = Fetcher(timeout=(2, 2)).fetch(f"{server}/flaky")
    assert r.status == 200 and _Handler.hits["flaky"] == 3


def test_fetch_rejects_non_html_and_errors(server):
    with pytest.raises(FetchError, match="not an HTML"):
        Fetcher().fetch(f"{server}/pdf")
    with pytest.raises(FetchError):
        Fetcher(retries=0).fetch(f"{server}/missing")


def test_extractor_cleans_wikipedia_style_pages():
    ex = extract_main_text((FIXTURES / "wikipedia_like.html").read_text())
    for junk in ("[1]", "[ 2 ]", "[53]", "citation needed", "edit", "See also", "Osmotic power",
                 "Fundamentals and Applications", "Nanowire", "Categories", "Main page",
                 "For storage in general"):
        assert junk not in ex.text, junk
    assert "Pumped-storage hydroelectricity is the largest form" in ex.text
    assert "costs have fallen sharply." in ex.text  # no space left before the full stop
