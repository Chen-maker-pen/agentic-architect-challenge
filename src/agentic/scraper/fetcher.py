"""Robust page fetching.

Fixes PROBLEM 1 (fragile HTTP) and PROBLEM 3 (JavaScript-rendered pages):
* timeouts, retries with backoff on 429/5xx (honouring Retry-After), a real
  User-Agent, content-type and status checks, a download size cap;
* local files / file:// URLs for offline tests and demos;
* optional headless-browser rendering (Playwright) used only when the static HTML
  looks like an empty JavaScript app shell ("auto" mode), because a browser is
  ~10x slower and heavier than an HTTP GET.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ..common.observability import get_logger, log_event, metrics

log = get_logger("scraper.fetch")

USER_AGENT = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/131.0 Safari/537.36 agentic-summariser/1.0")
_SPA_MARKERS = re.compile(
    r'<div id="(?:root|app|__next|__nuxt)">\s*</div>|enable javascript|__NEXT_DATA__|'
    r"window\.__INITIAL_STATE__|ng-version=", re.IGNORECASE)


class FetchError(RuntimeError):
    pass


@dataclass
class FetchResult:
    url: str
    html: str
    status: int
    rendered: bool = False
    elapsed_ms: float = 0.0


def looks_like_js_shell(html: str, extracted_words: int) -> bool:
    """Little visible text + typical SPA markers -> content is built by JavaScript."""
    return extracted_words < 150 and bool(_SPA_MARKERS.search(html))


class Fetcher:
    def __init__(self, timeout: tuple[float, float] = (5, 20), retries: int = 3,
                 max_bytes: int = 5_000_000) -> None:
        self.timeout = timeout
        self.max_bytes = max_bytes
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT,
                                     "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.5",
                                     "Accept-Language": "en;q=0.9"})
        retry = Retry(total=retries, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504),
                      allowed_methods=("GET",), respect_retry_after_header=True)
        adapter = HTTPAdapter(max_retries=retry)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

    def fetch(self, url: str) -> FetchResult:
        start = time.perf_counter()
        local = _local_path(url)
        if local is not None:
            if not local.exists():
                raise FetchError(f"file not found: {local}")
            html = local.read_text(encoding="utf-8", errors="replace")
            return FetchResult(url, html, 200, elapsed_ms=_ms(start))
        if urlparse(url).scheme not in ("http", "https"):
            raise FetchError(f"unsupported URL: {url!r}")
        try:
            with self.session.get(url, timeout=self.timeout, stream=True) as resp:
                if resp.status_code >= 400:
                    raise FetchError(f"HTTP {resp.status_code} for {url}")
                ctype = resp.headers.get("Content-Type", "")
                if ctype and not any(t in ctype for t in ("html", "text", "xml")):
                    raise FetchError(f"not an HTML page (Content-Type: {ctype})")
                body = b""
                for block in resp.iter_content(64 * 1024):
                    body += block
                    if len(body) > self.max_bytes:
                        metrics.incr("scraper.truncated_download")
                        log_event(log, "fetch.size_cap", bytes=len(body))
                        break
                enc = resp.encoding if resp.encoding and "charset" in ctype.lower() \
                    else resp.apparent_encoding
                html = body.decode(enc or "utf-8", errors="replace")
                status = resp.status_code
        except requests.RequestException as exc:
            metrics.incr("scraper.fetch_error")
            raise FetchError(f"{type(exc).__name__}: {exc}") from exc
        log_event(log, "fetch.ok", url=url, status=status, kb=len(html) // 1024)
        return FetchResult(url, html, status, elapsed_ms=_ms(start))

    def render(self, url: str, timeout_s: float = 30) -> FetchResult:
        """Render with a headless browser. Optional dependency: pip install '.[js]'."""
        start = time.perf_counter()
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise FetchError("page needs JavaScript; install the optional browser with "
                             "`make install-js`") from exc
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            try:
                page = browser.new_page(user_agent=USER_AGENT)
                page.goto(url, wait_until="networkidle", timeout=timeout_s * 1000)
                html = page.content()
            finally:
                browser.close()
        metrics.incr("scraper.js_rendered")
        return FetchResult(url, html, 200, rendered=True, elapsed_ms=_ms(start))


def _local_path(url: str) -> Path | None:
    if url.startswith("file://"):
        return Path(urlparse(url).path)
    if "://" not in url:
        return Path(url)
    return None


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)
