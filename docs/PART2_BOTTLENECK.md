# Part 2: what was wrong with the scraper, and how it is fixed

The original script is in [`src/agentic/scraper/naive_scraper.py`](../src/agentic/scraper/naive_scraper.py),
with every problem marked inline. Run the side-by-side comparison:

```bash
python -m agentic.scraper tests/fixtures/long_article.html --compare
```

## The bottleneck

**The whole page goes to the LLM in one prompt.** On a long page this:

* exceeds the model's context window (hard failure), or
* makes the call slow and expensive (cost grows with input size), and
* gives weak summaries: models summarise the beginning and end of very long inputs
  well and skip the middle ("lost in the middle").

The naive extraction makes it worse: `soup.get_text()` includes menus, cookie banners,
footers, ads and sidebars, so a large part of the prompt is noise.

## All problems and fixes

| # | Problem in the original | Fix | Where |
|---|---|---|---|
| 1 | `requests.get` with no timeout, retries, status check, UA, size limit | Session with connect/read timeouts, retries with backoff on 429/5xx (honours `Retry-After`), status + content-type checks, 5 MB cap | `fetcher.py` |
| 2 | `get_text()` returns everything, noise included | Main-content extraction: drop non-content tags and noisy class/ids, prefer `<article>`/`<main>`, else the densest low-link block; de-duplicate lines | `extractor.py` |
| 3 | JavaScript-rendered pages are an empty shell | Detect SPA shells (little text + `<div id="root">`, `__NEXT_DATA__`, "enable JavaScript") and render with headless Chromium only then (`--render-js auto`) | `fetcher.py`, `pipeline.py` |
| 4 | **One giant prompt (the bottleneck)** | Token-budgeted chunks on paragraph boundaries; **map** (parallel, bounded pool) then **reduce**, recursively if the notes are still too long; hard cap on chunks per page | `summarizer.py` |
| 5 | No control over summary length | **Guardrail**: structured output (tl;dr + bullets); checks word/bullet limits, filler phrases, duplicates and numbers not in the source; asks the model to rewrite with the exact violations; finally enforces the limits deterministically, so the limit is a guarantee, not a request | `guardrail.py` |
| 6 | Any API error kills the run | Retries, circuit breaker and typed errors in the LLM client; each map/reduce step falls back to an extractive summariser | `common/llm.py`, `summarizer.py` |

## Why a guardrail and not just "please be concise" in the prompt?

A prompt instruction is a request; models routinely overshoot it, especially on long
inputs. The guardrail measures the output and repairs it. The model gets two chances to
fix it with precise feedback ("summary has 212 words; the limit is 150"), and if it
still fails a deterministic step guarantees the limit, so callers can rely on it.
