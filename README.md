# Agentic Architect Challenge

Submission by **Chit Naing** for the Developer Intern assessment. Three parts, one codebase,
built with **LangGraph** and **Google Gemini**:

| Part | What it is | Code | Docs |
|---|---|---|---|
| 1 | Support-email agent: classify → escalate critical issues **before** drafting → grounded draft → refund-policy guard | `src/agentic/support_agent/` | [Design](docs/PART1_DESIGN.md) |
| 2 | Scraper + summariser: the broken script, the bottleneck, the fix and a conciseness guardrail | `src/agentic/scraper/` | [Bottleneck & fixes](docs/PART2_BOTTLENECK.md) |
| 3 | Document Q&A agent with conversation memory and a calculator it calls only when needed | `src/agentic/doc_agent/` | below |

Architecture summary (1 page): [docs/ARCHITECTURE.pdf](docs/ARCHITECTURE.pdf)

## Requirements coverage

| Assessment requirement | Where it is met |
|---|---|
| **P1** Classify emails into multiple categories | `support_agent/classifier.py`: multi-label, schema-validated, with confidence; keyword fallback |
| **P1** Draft responses from a knowledge base (PDFs/FAQs) | `common/retrieval.py` (Markdown + PDF, BM25) and `support_agent/drafting.py` (cited, grounded) |
| **P1** Route data loss / outage / breach / >3 contacts in 7 days to a human, **before drafting** | `support_agent/escalation.py` runs as the first graph node; escalated emails are never drafted |
| **P1** No hallucinated refund policy | `support_agent/refund_guard.py`: citation, number and promise checks + LLM judge, reflection loop, verbatim fallback |
| **P2** Hypothetical original script, written by me | `scraper/naive_scraper.py` (the assessment gave no script, so I wrote the typical one, with every problem marked) |
| **P2** Identify the bottleneck and fix the scraping logic | [docs/PART2_BOTTLENECK.md](docs/PART2_BOTTLENECK.md), `scraper/fetcher.py`, `extractor.py`, `summarizer.py` |
| **P2** Guardrail for a concise summary | `scraper/guardrail.py`: limits checked, model rewrite with feedback, then hard-enforced |
| **P3** Agent over a single sample document | `doc_agent/data/sample_document.md` + `doc_agent/agent.py` |
| **P3** Open-source framework | LangGraph `StateGraph` with Google Gemini API calls |
| **P3** Conversation memory | LangGraph checkpointer per conversation + user profile (remembers the name) |
| **P3** Tool called only when necessary | `plan` node decides; safe calculator in `doc_agent/tools.py` |
| Run instructions (dependencies, API key) | [Quick start](#quick-start) and [Troubleshooting](#troubleshooting) below |
| 1-page PDF: architecture, trade-offs, failure points | [docs/ARCHITECTURE.pdf](docs/ARCHITECTURE.pdf) |
| Reliability, code quality, agentic logic, AgentOps | [Reliability and operations](#reliability-and-operations-agentops), 97 tests, CI, evaluation gate |

---

## Quick start

Requirements: Python 3.10+ (macOS ships 3.9: run `brew install python@3.12` and use
`python3.12 -m venv .venv` below).

```bash
git clone https://github.com/Chen-maker-pen/agentic-architect-challenge.git
cd agentic-architect-challenge
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env                                  # then paste your key (optional)
```

**API key.** Get a free Gemini key at <https://aistudio.google.com/apikey> and set
`GEMINI_API_KEY` in `.env`. Set `GEMINI_MODEL` to any Gemini text model your key can use
(default `gemini-3.5-flash-lite`). Free-tier keys allow only a few requests per minute, so calls
are paced at `LLM_RPM=10` by default and a `429` waits as long as Gemini asks before retrying.
With a paid key, set `LLM_RPM=0`.

**No key? Everything still runs.** Without a key the project runs in **offline mode**: every
LLM step uses its deterministic fallback (keyword classifier, verbatim-KB replies,
extractive summaries, rule-based planner). This is also how the tests and CI run, and it
shows the system degrading gracefully instead of crashing.

```bash
make test            # 97 tests, offline, ~3 s        (or: python -m pytest)
make eval            # Part 1 evaluation on labelled emails
make demo-support    # Part 1: process 14 sample emails
make demo-scraper    # Part 2: summarise a long local page (no network needed)
python -m agentic.doc_agent --demo   # Part 3: scripted conversation
python -m agentic.doc_agent          # Part 3: chat interactively
```

No `make` (Windows)? Run the commands from the `Makefile` directly, e.g.
`python -m agentic.support_agent --all`.

Optional, for JavaScript-heavy pages in Part 2: `make install-js` (installs Playwright + Chromium).

---

## Part 1: support-email agent

```bash
python -m agentic.support_agent --all --show-drafts
python -m agentic.support_agent --id E02          # one email, with its draft
python -m agentic.support_agent --file my_emails.json --verbose
```

```
rule_check → classify ─(critical / 4+ contacts in 7 days)→ handoff_to_human (P1, no draft)
                      └→ retrieve → draft → verify ─ok→ finalize
                                       ↑        │
                                       └─issues─┘ (max 2 attempts) → safe_fallback (verbatim policy + human)
```

* **Rules before the LLM.** Data loss / outage / breach detection and the
  "more than 3 contacts in 7 days" check are plain, tested code that runs first. The LLM
  can add an escalation it understands semantically but can never remove one, so a
  prompt-injected email cannot talk its way out of escalation.
* **Grounded drafts.** Only retrieved knowledge-base passages (Markdown or PDF) may be used,
  and the draft must cite their ids.
* **Refund guard.** Every number, duration and promise in a refund sentence is checked against the
  cited refund policy, then an LLM judge looks for meaning-level errors. Failed checks go
  back to the drafter as feedback (reflection loop), and the final fallback quotes the policy verbatim.
* **Every outcome is explicit**: `draft_ready`, `needs_human_review` or `escalated_to_human`,
  with reasons, citations and a trace id, written to `runs/*.jsonl` as an audit log.

Sample data lives in `src/agentic/support_agent/data/` (KB, 14 labelled emails, contact history).

## Part 2: scraper and summariser

```bash
python -m agentic.scraper https://en.wikipedia.org/wiki/Grid_energy_storage --max-words 120
python -m agentic.scraper tests/fixtures/long_article.html --compare   # naive vs fixed
python -m agentic.scraper <url> --json
```

**Bottleneck:** the original sends the entire, noisy page to the LLM in one call, which
breaks the context window, costs and slows down linearly, and summarises long inputs badly.
**Fix:** robust fetching, main-content extraction, JavaScript rendering only when needed, and token-budgeted
**map-reduce** summarisation. **Guardrail:** structured output, checked against word/bullet
limits, filler, duplicates and numbers not in the source. It is rewritten by the model with
precise feedback, then hard-enforced. Details: [docs/PART2_BOTTLENECK.md](docs/PART2_BOTTLENECK.md).

## Part 3: document Q&A agent

```
start_turn → remember → retrieve → plan ─(calculator)→ call_tool ─┐
                                    ↑                              │
                                    └──────────────────────────────┘
                                    └─(answer / step limit)→ answer
```

* **Framework:** LangGraph `StateGraph`, with an `InMemorySaver` checkpointer per `thread_id`.
* **Memory:** the full conversation and a `user_profile` (e.g. the name) persist across turns.
  Prompts include only the last 8 messages to bound cost, but always include the profile.
* **Tool decision:** the `plan` node returns a structured decision
  (`answer` or `calculator` with an expression and a one-line reason). Document facts are answered
  directly, and arithmetic that is not in the document goes to the calculator. At most 3 tool calls
  are allowed per turn. Tool errors go back to the planner instead of crashing the turn.
* **Safe calculator:** whitelisted AST evaluation (no `eval`), with limits on exponents and result size.
* **Sample document:** `src/agentic/doc_agent/data/sample_document.md` (a fictional product guide
  with prices, so questions like *"What would Pro cost per year for 15 users, paid annually?"* need the tool).

---

## Reliability and operations (AgentOps)

| Concern | Implementation |
|---|---|
| Provider errors | Timeouts, retries with jittered exponential backoff (5xx/timeouts), 429s wait for Gemini's `retryDelay` and pause all workers, daily-quota errors fail fast, malformed-JSON retry, circuit breaker (not tripped by rate limits), shared rate limiter (`common/llm.py`) |
| Graceful degradation | Every LLM step has a deterministic fallback, and the fallbacks used are recorded per result |
| Load | Concurrent batch processing with per-item isolation; bounded thread pools; chunk caps per page |
| Observability | Trace id on every log line; `LOG_FORMAT=json` for log shippers; counters + latency per step (`metrics.snapshot()`); JSONL audit log |
| Testing | 97 offline tests with a scripted `FakeLLM`: escalation rules, refund guard, graph routing, reflection loop, retries, circuit breaker, calculator safety, memory, tool choice, extractor, chunking, guardrail limits, real HTTP retries against a local server |
| CI | GitHub Actions: lint (ruff), tests on Python 3.10 and 3.12, and a **safety gate** that fails the build if any critical email is not escalated |

## Trade-offs

* **BM25 instead of embeddings.** It is deterministic, explainable, free and needs no vector DB, which is right for a small KB.
  The retriever is one class, so a hybrid version can replace it later.
* **JSON planning instead of native function calling** for Part 3. It is provider-agnostic, every
  decision is logged with its reasoning, and it is trivially testable. Native tool calling
  would also work.
* **Rules + LLM** for escalation: rules for guaranteed behaviour, the LLM for paraphrases.
* **Character-based token estimate** (~4 chars/token) instead of a tokenizer dependency: good enough for budgeting.
* **In-memory checkpointer**: memory lasts for the process. `SqliteSaver` or `PostgresSaver` is a one-line swap.

## Troubleshooting

| What you see | Fix |
|---|---|
| `requires a different Python: 3.9` | Install Python 3.10+ and recreate the venv (`python3.12 -m venv .venv`) |
| `LLM: offline` although you have a key | The key is not saved in `.env`: `grep GEMINI_API_KEY .env` must show the key after `=` |
| `status=429` warnings, `fallback:` on some emails | Free-tier rate limit: lower `LLM_RPM` in `.env` (e.g. 5) and run again |
| A warning mentioning `PerDay` | The daily free quota is used up: try tomorrow or another `GEMINI_MODEL` |
| `404` / model not found | Set `GEMINI_MODEL` to a model listed in Google AI Studio |
| See every LLM call and error | Add `--verbose` to any command |

## Project layout

```
src/agentic/
  common/         config, LLM client (Gemini + offline), observability, retrieval, text utils
  support_agent/  Part 1: escalation rules, classifier, drafting, refund guard, graph, eval, data/
  scraper/        Part 2: naive_scraper.py (original), fetcher, extractor, summarizer, guardrail
  doc_agent/      Part 3: agent graph, tools, data/sample_document.md
tests/            pytest suite + HTML fixtures
docs/             design docs + ARCHITECTURE.pdf
scripts/          fixture and PDF generators
```
