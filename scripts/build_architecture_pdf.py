"""Build docs/ARCHITECTURE.pdf: the one-page architecture summary."""

from pathlib import Path

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

OUT = Path(__file__).resolve().parents[1] / "docs" / "ARCHITECTURE.pdf"
INK = colors.HexColor("#1f2937")
MUTED = colors.HexColor("#6b7280")
ACCENT = colors.HexColor("#2563eb")
SOFT = colors.HexColor("#eff6ff")
WARN = colors.HexColor("#fef3c7")
OK = colors.HexColor("#ecfdf5")
LINE = colors.HexColor("#cbd5e1")

H1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=14, leading=17, textColor=INK)
SUB = ParagraphStyle("sub", fontName="Helvetica", fontSize=8, leading=10, textColor=MUTED)
H2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=9.2, leading=12, textColor=ACCENT,
                    spaceBefore=5, spaceAfter=2)
BODY = ParagraphStyle("b", fontName="Helvetica", fontSize=7.9, leading=10.0, textColor=INK,
                      alignment=TA_LEFT)
CELL = ParagraphStyle("c", parent=BODY, fontSize=7.4, leading=9.0)
CELLB = ParagraphStyle("cb", parent=CELL, fontName="Helvetica-Bold")


def box(d, x, y, w, h, text, fill=SOFT, bold=False, size=6.8, sub=None):
    d.add(Rect(x, y, w, h, rx=3, ry=3, fillColor=fill, strokeColor=LINE, strokeWidth=0.7))
    ty = y + h / 2 + (2 if sub else -2.3)
    d.add(String(x + w / 2, ty, text, fontName="Helvetica-Bold" if bold else "Helvetica",
                 fontSize=size, fillColor=INK, textAnchor="middle"))
    if sub:
        d.add(String(x + w / 2, ty - 8, sub, fontName="Helvetica", fontSize=5.6,
                     fillColor=MUTED, textAnchor="middle"))


def arrow(d, x1, y1, x2, y2, label=None):
    d.add(Line(x1, y1, x2, y2, strokeColor=MUTED, strokeWidth=0.8))
    import math

    a = math.atan2(y2 - y1, x2 - x1)
    s = 3.2
    d.add(Polygon([x2, y2, x2 - s * math.cos(a - 0.45), y2 - s * math.sin(a - 0.45),
                   x2 - s * math.cos(a + 0.45), y2 - s * math.sin(a + 0.45)],
                  fillColor=MUTED, strokeColor=MUTED))
    if label:
        d.add(String((x1 + x2) / 2, (y1 + y2) / 2 + 2.5, label, fontName="Helvetica-Oblique",
                     fontSize=5.4, fillColor=MUTED, textAnchor="middle"))


def part1_diagram(width):
    d = Drawing(width, 74)
    w, h, y = 66, 22, 38
    xs = [0, 84, 196, 280, 364, 448]
    labels = [("rule_check", "deterministic"), ("classify", "LLM, schema"),
              ("retrieve", "BM25 + policy"), ("draft", "grounded, cited"),
              ("verify", "refund guard"), ("finalize", "draft_ready")]
    for x, (t, s) in zip(xs, labels, strict=True):
        box(d, x, y, w, h, t, OK if t in ("rule_check", "verify") else SOFT, True, sub=s)
    arrow(d, xs[0] + w, y + h / 2, xs[1], y + h / 2)
    arrow(d, xs[1] + w, y + h / 2, xs[2], y + h / 2, "normal")
    arrow(d, xs[2] + w, y + h / 2, xs[3], y + h / 2)
    arrow(d, xs[3] + w, y + h / 2, xs[4], y + h / 2)
    arrow(d, xs[4] + w, y + h / 2, xs[5], y + h / 2, "ok")
    # escalation branch
    box(d, xs[1] - 10, 2, 86, 20, "handoff_to_human", WARN, True, sub="P1, never drafted")
    arrow(d, xs[1] + w / 2, y, xs[1] + w / 2, 22)
    d.add(String(xs[1] + w / 2 + 4, 29, "breach / outage / data loss / >3 in 7d",
                 fontName="Helvetica-Oblique", fontSize=5.4, fillColor=MUTED))
    # reflection loop + fallback
    d.add(Line(xs[4] + w / 2, y + h, xs[4] + w / 2, y + h + 9, strokeColor=MUTED, strokeWidth=0.8))
    d.add(Line(xs[4] + w / 2, y + h + 9, xs[3] + w / 2, y + h + 9, strokeColor=MUTED,
               strokeWidth=0.8))
    arrow(d, xs[3] + w / 2, y + h + 9, xs[3] + w / 2, y + h)
    d.add(String((xs[3] + xs[4]) / 2 + w / 2, y + h + 11, "issues fed back (max 2)",
                 fontName="Helvetica-Oblique", fontSize=5.4, fillColor=MUTED, textAnchor="middle"))
    box(d, xs[4] + 6, 2, 104, 20, "safe_fallback", WARN, True, sub="verbatim policy + human")
    arrow(d, xs[4] + w / 2, y, xs[4] + w / 2, 22)
    return d


def bullets(items):
    return [Paragraph(f"• {t}", CELL) for t in items]


def main() -> None:
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=1.3 * cm, rightMargin=1.3 * cm,
                            topMargin=1.0 * cm, bottomMargin=0.9 * cm,
                            title="Agentic Architect Challenge: Architecture",
                            author="Chit Naing")
    W = A4[0] - 2.6 * cm
    s = []
    s.append(Paragraph("Agentic Architect Challenge: Architecture, Trade-offs and Failure Points", H1))
    s.append(Paragraph("Chit Naing · Developer Intern assessment · "
                       "github.com/Chen-maker-pen/agentic-architect-challenge · "
                       "Python 3.10+, LangGraph, Google Gemini, pydantic, pytest", SUB))
    s.append(Spacer(1, 5))

    s.append(Paragraph("System overview", H2))
    s.append(Paragraph(
        "Three agents share one core. <b>common/llm.py</b> hides the provider behind a small "
        "interface (Gemini today; any model tomorrow) and adds timeouts, jittered retries, a "
        "circuit breaker, a rate limiter and schema-validated JSON output. Every LLM step has a "
        "<b>deterministic fallback</b>, so the system degrades instead of failing, and runs fully "
        "offline (that is how the 97 tests and CI run). <b>observability.py</b> gives every "
        "email/chat turn/scrape a trace id on each structured (JSON) log line, plus counters and "
        "latency per step. <b>retrieval.py</b> chunks Markdown/PDF by heading and ranks with BM25.",
        BODY))

    s.append(Paragraph("Part 1: support-email agent (LangGraph state machine)", H2))
    s.append(part1_diagram(W))
    s.append(Paragraph(
        "<b>Safety before intelligence:</b> escalation rules are code and run first; the LLM "
        "classifier may add a critical signal (paraphrases) but never remove one, so prompt "
        "injection cannot avoid escalation. <b>No refund hallucination:</b> refund emails always "
        "retrieve the policy; the guard checks citations, every number/duration/amount and risky "
        "promise against the cited policy text, then an LLM judge; failures trigger a "
        "reflection loop and finally a verbatim-policy reply for human review. Low confidence "
        "also routes to a human. Every decision is written to a JSONL audit log.", BODY))

    col = (W - 12) / 2
    p2 = [Paragraph("Part 2: scraper fix + guardrail", H2), Paragraph(
        "<b>Bottleneck</b> (shown in naive_scraper.py, a hypothetical original I wrote): it sent "
        "the whole, noisy page in one prompt, so long pages "
        "overflow the context window, cost and latency grow with size, and the middle is lost. "
        "<b>Fix:</b> robust fetch (timeouts, retries, size cap); main-content extraction; "
        "headless rendering only for JavaScript shells; token-budgeted <b>map-reduce</b> "
        "(parallel, recursive, capped). <b>Guardrail:</b> structured tl;dr + bullets checked for "
        "word/bullet limits, filler, duplicates and numbers not in the source; the model rewrites "
        "with exact feedback, then limits are enforced in code, so the limit is guaranteed.", BODY)]
    p3 = [Paragraph("Part 3: document Q&amp;A agent", H2), Paragraph(
        "Graph: start_turn, remember, retrieve, <b>plan</b>, call_tool (loop), answer. "
        "<b>Memory:</b> LangGraph checkpointer per thread keeps the conversation and a user "
        "profile (name); prompts use the last 8 messages plus the profile. <b>Tool use is a "
        "decision:</b> the planner returns {action, tool_input, thought}; document facts are "
        "answered directly, arithmetic goes to a safe AST calculator (no eval). Max 3 tool calls "
        "per turn; tool errors are fed back to the planner instead of crashing.", BODY)]
    t = Table([[p2, p3]], colWidths=[col, col])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                           ("RIGHTPADDING", (0, 0), (0, 0), 12), ("RIGHTPADDING", (1, 0), (1, 0), 0)]))
    s.append(t)

    trade = [
        ["Decision", "Why", "Cost / when to change"],
        ["Rules + LLM for escalation", "Guaranteed, testable, injection-proof; LLM adds recall",
         "Regex upkeep; tune with reviewer feedback"],
        ["BM25, not embeddings", "Deterministic, explainable, free, no vector DB",
         "Weaker on paraphrase; go hybrid as KB grows"],
        ["JSON planner, not native tool calls", "Provider-agnostic, every decision logged and testable",
         "Slightly more prompt; native calls are a swap"],
        ["Human review of drafts by default", "Safe launch; approval rate becomes the KPI",
         "Slower; auto-send per category later"],
        ["In-memory checkpointer, thread pool", "Zero setup for reviewers",
         "Postgres checkpointer + queue workers in prod"],
    ]
    fail = [
        ["Failure point", "Handling"],
        ["LLM timeout / 5xx / rate limit", "Pacing, retries (429 waits retryDelay), circuit breaker, fallback"],
        ["Malformed or off-schema output", "pydantic validation, one retry, then fallback"],
        ["Critical email missed", "Rules first; CI fails if escalation recall < 100%"],
        ["Invented refund terms", "Number/promise checks, judge, reflection, verbatim fallback"],
        ["Prompt injection in input", "Input marked untrusted; output verified, not trusted"],
        ["Unexpected exception", "Email goes to human queue with reason, never dropped"],
        ["Huge / JS-only / noisy page", "Size cap, chunk cap, JS render, clear error"],
        ["Agent loops", "Max 3 tool calls, max 2 drafts, graph recursion limit"],
    ]

    def table(rows, widths):
        data = [[Paragraph(c, CELLB if i == 0 else CELL) for c in r] for i, r in enumerate(rows)]
        tb = Table(data, colWidths=widths)
        tb.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), SOFT), ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE),
            ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 1.6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6), ("LEFTPADDING", (0, 0), (-1, -1), 3)]))
        return tb

    left = [Paragraph("Trade-offs", H2), table(trade, [col * 0.30, col * 0.38, col * 0.32])]
    right = [Paragraph("Failure points", H2), table(fail, [col * 0.38, col * 0.62])]
    both = Table([[left, right]], colWidths=[col, col])
    both.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                              ("RIGHTPADDING", (0, 0), (0, 0), 12), ("RIGHTPADDING", (1, 0), (1, 0), 0)]))
    s.append(both)

    s.append(Paragraph("Testing and operations", H2))
    s.append(Paragraph(
        "97 offline pytest tests with a scripted FakeLLM cover escalation rules (incl. injection "
        "and the 7-day boundary), the refund guard, graph routing and the reflection loop, retries "
        "and the circuit breaker, calculator safety, memory isolation per thread, tool choice, "
        "extraction, chunk budgets, guardrail limits and real HTTP retries. GitHub Actions runs "
        "lint, tests on Python 3.10/3.12 and an evaluation safety gate. Metrics to alert on in "
        "production: fallback rate, escalation volume, guard blocks, redraft rate, p95 latency, "
        "reviewer edit rate.", BODY))
    doc.build(s)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
