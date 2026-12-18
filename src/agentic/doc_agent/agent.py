"""Document Q&A agent built as a LangGraph state machine.

Graph (one user turn)::

    start_turn -> remember -> retrieve -> plan --(action=calculator)--> call_tool --+
                                           ^                                         |
                                           +-----------------------------------------+
                                           |
                                           +--(action=answer or step limit)--> answer -> END

* **Memory**: a LangGraph checkpointer stores the whole state per ``thread_id``,
  so the conversation and the ``user_profile`` (e.g. the user's name) survive
  across turns. Only the last ``HISTORY_WINDOW`` messages go into prompts, but
  the profile is always included, so the name is never "forgotten".
* **Tool use is a decision**: the ``plan`` node asks the LLM for a structured
  decision (answer now vs. call the calculator, with its reasoning). Plain
  document questions are answered without the tool.
* **Bounded loop**: at most ``MAX_TOOL_STEPS`` tool calls per turn, so a
  confused model cannot loop forever.
"""

from __future__ import annotations

import operator
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from ..common.llm import LLMClient, LLMError, build_llm
from ..common.observability import get_logger, log_event, metrics, new_trace_id, span
from ..common.retrieval import BM25Retriever
from ..common.text import split_sentences, tokenize
from .tools import TOOLS, ToolError

log = get_logger("doc_agent")

DEFAULT_DOC = Path(__file__).parent / "data" / "sample_document.md"
MAX_TOOL_STEPS = 3
HISTORY_WINDOW = 8
FOLLOWUP_MIN_SCORE = 2.0


# --------------------------------------------------------------------------- state
def _merge(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    return {**(a or {}), **{k: v for k, v in (b or {}).items() if v}}


class AgentState(TypedDict, total=False):
    messages: Annotated[list[dict[str, str]], operator.add]  # whole conversation
    user_profile: Annotated[dict[str, Any], _merge]          # long-lived facts
    question: str                                            # this turn
    context: list[dict[str, str]]                            # retrieved passages
    tool_calls: list[dict[str, str]]                         # this turn's tool calls
    plan: dict[str, Any]
    answer: str


class ProfileUpdate(BaseModel):
    name: str | None = Field(None, description="The user's name if they just told us")


class Plan(BaseModel):
    thought: str = Field(description="One sentence: why this action")
    action: Literal["calculator", "answer"]
    tool_input: str | None = Field(None, description="Arithmetic expression for the calculator")
    profile_update: ProfileUpdate = Field(default_factory=ProfileUpdate)


@dataclass
class AgentReply:
    answer: str
    tool_calls: list[dict[str, str]] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    trace_id: str = ""


# --------------------------------------------------------------------------- prompts
PLAN_SYSTEM = """You are the planning step of a question-answering agent for ONE document.
Decide the next action and reply in JSON.

Rules:
- action "calculator": ONLY when answering needs arithmetic whose result is not written
  in the document (totals, discounts, multiplications). Put a plain arithmetic
  expression in tool_input using numbers from the document/conversation.
  Do not call it if the needed result is already in TOOL RESULTS.
- action "answer": in every other case (facts from the document, small talk,
  questions about the user or the conversation).
- If the user tells you their name, put it in profile_update.name.
"""

ANSWER_SYSTEM = """You answer questions about the document below and chat with the user.
- Use ONLY the DOCUMENT PASSAGES and TOOL RESULTS for facts. If they do not contain
  the answer, say the document does not cover it. Never invent prices or numbers.
- Use the USER PROFILE and CONVERSATION for personal context (e.g. the user's name).
- When you use a calculator result, show the calculation briefly.
- Be concise: at most 4 sentences unless asked for detail."""


def _format_history(messages: list[dict[str, str]]) -> str:
    recent = messages[-HISTORY_WINDOW:]
    return "\n".join(f"{m['role'].upper()}: {m['content']}" for m in recent) or "(none)"


def _format_context(ctx: list[dict[str, str]]) -> str:
    return "\n\n".join(f"[{c['id']}] ({c['title']}) {c['text']}" for c in ctx) or "(none)"


def _format_tools(calls: list[dict[str, str]]) -> str:
    return "\n".join(f"{c['tool']}({c['input']}) -> {c['output']}" for c in calls) or "(none)"


# --------------------------------------------------------------------------- fallbacks
_NAME_PATTERNS = [
    re.compile(r"\bmy name is ([A-Z][a-zA-Z'-]+)", re.IGNORECASE),
    re.compile(r"\bcall me ([A-Z][a-zA-Z'-]+)", re.IGNORECASE),
    re.compile(r"\bI(?:'m| am) ([A-Z][a-zA-Z'-]+)\b"),  # case-sensitive: "I'm Tay", not "I'm curious"
]
_ARITH = re.compile(r"[-+(]?\s*\d[\d.,]*(?:\s*(?:[-+*/x×^%]|\*\*)\s*\(?\s*\d[\d.,]*\)?)+")


def extract_name(text: str) -> str | None:
    for pat in _NAME_PATTERNS:
        m = pat.search(text)
        if m:
            return m.group(1).capitalize()
    return None


_PRICE = re.compile(r"\bThe (\w+) plan costs \$(\d+(?:\.\d+)?) per user per month", re.IGNORECASE)
_DISCOUNT = re.compile(r"(\d+(?:\.\d+)?)% discount", re.IGNORECASE)
_COUNT = re.compile(r"\b(\d+)\s+(?:users?|people|seats|members|employees)\b", re.IGNORECASE)
_MONTHS = re.compile(r"\b(\d+)\s+months?\b", re.IGNORECASE)


def _num(x: float) -> str:
    return f"{x:g}"


def word_problem_plan(question: str, doc_text: str) -> Plan | None:
    """Offline planner for cost questions written in words ("Pro for 15 users per year,
    paid annually?"): read the figures from the DOCUMENT and build the expression."""
    q = question.lower()
    if not re.search(r"\b(cost|price|pay|how much|total|spend)\b", q):
        return None
    prices = {name.lower(): float(p) for name, p in _PRICE.findall(doc_text)}
    plan = next((name for name in prices if re.search(rf"\b{re.escape(name)}\b", q)), None)
    if plan is None:
        return None
    factors = [_num(prices[plan])]
    why = [f"{plan.title()} costs ${_num(prices[plan])} per user per month"]
    if m := _COUNT.search(question):
        factors.append(m.group(1))
        why.append(f"{m.group(1)} users")
    if re.search(r"\b(year|yearly|annual|annually|12 months)\b", q):
        factors.append("12")
        why.append("12 months")
    elif m := _MONTHS.search(question):
        factors.append(m.group(1))
        why.append(f"{m.group(1)} months")
    if re.search(r"\b(annual|annually|yearly) (?:billing|plan|payment)|\bpay(?:ing)? (?:annually|yearly)"
                 r"|\b(?:paid|billed) (?:annually|yearly)", q) and (d := _DISCOUNT.search(doc_text)):
        factors.append(_num(1 - float(d.group(1)) / 100))
        why.append(f"{d.group(1)}% discount for paying annually")
    if len(factors) < 2:
        return None
    return Plan(thought="; ".join(why), action="calculator", tool_input=" * ".join(factors))


def heuristic_plan(question: str, tool_calls: list[dict[str, str]], doc_text: str = "") -> Plan:
    """Offline planner: explicit arithmetic, or a cost question the document's figures
    can answer, goes to the calculator. Everything else is answered from the document."""
    if tool_calls:
        return Plan(thought="calculation done", action="answer")
    m = _ARITH.search(question)
    if m:
        expr = m.group(0).replace("x", "*").replace("×", "*").strip()
        return Plan(thought="explicit arithmetic in question", action="calculator",
                    tool_input=expr)
    word = word_problem_plan(question, doc_text)
    if word is not None:
        return word
    return Plan(thought="no arithmetic needed", action="answer")


def _best_sentences(question: str, ctx: list[dict[str, str]], n: int = 2) -> str:
    """Extractive answer for offline mode. Words that are rare in the passages
    (e.g. "Pro") count more than common ones (e.g. "plan"), only sentences close to
    the best score are kept, and a following "It ..." sentence is kept with its
    subject so the answer reads naturally."""
    q = set(tokenize(question))
    sents = [(ci, si, sent) for ci, c in enumerate(ctx) for si, sent in enumerate(split_sentences(c["text"]))]
    if not sents or not q:
        return ""
    df: dict[str, int] = {}
    for _, _, sent in sents:
        for t in set(tokenize(sent)):
            df[t] = df.get(t, 0) + 1
    def score(sent: str) -> float:
        return sum(1 / df[t] for t in q & set(tokenize(sent)))
    scored = sorted(((score(x[2]), x) for x in sents), key=lambda t: t[0], reverse=True)
    best = scored[0][0]
    if best <= 0:
        return ""
    keep = [x for sc, x in scored if sc >= 0.75 * best][:n]
    by_pos = {(ci, si): sent for ci, si, sent in sents}
    extra = [(ci, si + 1, by_pos[(ci, si + 1)]) for ci, si, _ in keep
             if by_pos.get((ci, si + 1), "").startswith(("It ", "They ", "This "))]
    chosen = sorted(set(keep + extra))
    return " ".join(sent for _, _, sent in chosen)


# --------------------------------------------------------------------------- agent
class DocAgent:
    def __init__(self, llm: LLMClient | None = None, doc_path: Path = DEFAULT_DOC,
                 checkpointer: Any | None = None) -> None:
        self.llm = llm or build_llm()
        self.retriever = BM25Retriever.from_paths([doc_path], max_chars=500)
        self._doc_text = " ".join(c.text for c in self.retriever.chunks)
        self.graph = self._build().compile(checkpointer=checkpointer or InMemorySaver())

    # ---- nodes
    def _start_turn(self, state: AgentState) -> dict[str, Any]:
        q = state["question"]
        return {"messages": [{"role": "user", "content": q}], "tool_calls": [], "plan": {}}

    def _remember(self, state: AgentState) -> dict[str, Any]:
        name = extract_name(state["question"])
        if name:
            log_event(log, "memory.profile_update", name=name)
            return {"user_profile": {"name": name}}
        return {}

    def _retrieve(self, state: AgentState) -> dict[str, Any]:
        query = state["question"]
        hits = self.retriever.search(query, k=3)
        # Follow-ups like "and for Enterprise?" match weakly on their own: retry with
        # the previous user question as extra context.
        users = [m["content"] for m in state.get("messages", []) if m["role"] == "user"]
        if (not hits or hits[0].score < FOLLOWUP_MIN_SCORE) and len(users) >= 2:
            hits = self.retriever.search(f"{users[-2]} {query}", k=3)
        ctx = [{"id": h.chunk.id, "title": h.chunk.title, "text": h.chunk.text} for h in hits]
        log_event(log, "retrieve", hits=[h.chunk.id for h in hits])
        return {"context": ctx}

    def _plan(self, state: AgentState) -> dict[str, Any]:
        calls = state.get("tool_calls", [])
        prompt = (
            "TOOLS:\n" + "\n".join(f"- {t.name}: {t.description}" for t in TOOLS.values())
            + f"\n\nUSER PROFILE: {state.get('user_profile') or {}}"
            + f"\n\nCONVERSATION:\n{_format_history(state.get('messages', []))}"
            + f"\n\nDOCUMENT PASSAGES:\n{_format_context(state.get('context', []))}"
            + f"\n\nTOOL RESULTS THIS TURN:\n{_format_tools(calls)}"
            + f"\n\nCURRENT QUESTION: {state['question']}"
        )
        try:
            plan = self.llm.generate_json(prompt, Plan, system=PLAN_SYSTEM)
            if plan.action == "calculator" and not plan.tool_input:
                plan = Plan(thought="calculator chosen without input", action="answer")
        except LLMError as exc:
            metrics.incr("doc_agent.plan_fallback")
            log_event(log, "plan.fallback", reason=str(exc)[:120])
            plan = heuristic_plan(state["question"], calls, self._doc_text)
        log_event(log, "plan", action=plan.action, thought=plan.thought)
        update: dict[str, Any] = {"plan": plan.model_dump()}
        if plan.profile_update.name:
            update["user_profile"] = {"name": plan.profile_update.name}
        return update

    def _call_tool(self, state: AgentState) -> dict[str, Any]:
        plan = state["plan"]
        tool = TOOLS["calculator"]
        arg = plan.get("tool_input") or ""
        with span(log, "tool.calculator", input=arg):
            try:
                out = tool.run(arg)
                metrics.incr("tool.calculator.ok")
            except ToolError as exc:
                # Feed the error back to the planner instead of crashing the turn.
                out = f"ERROR: {exc}"
                metrics.incr("tool.calculator.error")
        call = {"tool": tool.name, "input": arg, "output": out}
        if plan.get("thought"):
            call["why"] = plan["thought"]
        return {"tool_calls": [*state.get("tool_calls", []), call]}

    def _answer(self, state: AgentState) -> dict[str, Any]:
        prompt = (
            f"USER PROFILE: {state.get('user_profile') or {}}"
            f"\n\nCONVERSATION:\n{_format_history(state.get('messages', []))}"
            f"\n\nDOCUMENT PASSAGES:\n{_format_context(state.get('context', []))}"
            f"\n\nTOOL RESULTS:\n{_format_tools(state.get('tool_calls', []))}"
            f"\n\nQUESTION: {state['question']}"
        )
        try:
            answer = self.llm.generate(prompt, system=ANSWER_SYSTEM, max_tokens=400)
        except LLMError as exc:
            metrics.incr("doc_agent.answer_fallback")
            log_event(log, "answer.fallback", reason=str(exc)[:120])
            answer = self._fallback_answer(state)
        return {"answer": answer, "messages": [{"role": "assistant", "content": answer}]}

    @staticmethod
    def _fallback_answer(state: AgentState) -> str:
        q = state["question"].lower()
        profile = state.get("user_profile") or {}
        name = profile.get("name")
        if "my name" in q and "?" in q or q.startswith(("who am i", "what's my name")):
            return f"Your name is {name}." if name else "You haven't told me your name yet."
        just_named = extract_name(state["question"])
        if just_named and len(q.split()) <= 6:
            return f"Nice to meet you, {just_named}! Ask me anything about the Nimbus Drive guide."
        calls = state.get("tool_calls", [])
        if calls:
            last = calls[-1]
            if last["output"].startswith("ERROR"):
                return f"I couldn't calculate that: {last['output'][7:]}"
            result = last["output"].split("=")[-1].strip()
            why = last.get("why", "")
            if why and why != "explicit arithmetic in question":
                try:
                    pretty = f"${float(result):,.2f}".replace(".00", "")
                except ValueError:
                    pretty = result
                return (f"From the document: {why}. Calculation: {last['output']}, "
                        f"so the total is {pretty}.")
            return f"{last['input']} = {result}"
        ctx = state.get("context", [])
        best = _best_sentences(state["question"], ctx)
        if best:
            greet = f"{name}, " if name else ""
            return f"{greet}according to the document: {best}"
        return "I couldn't find that in the document."

    # ---- wiring
    @staticmethod
    def _route_after_plan(state: AgentState) -> str:
        wants_tool = state.get("plan", {}).get("action") == "calculator"
        if wants_tool and len(state.get("tool_calls", [])) < MAX_TOOL_STEPS:
            return "call_tool"
        return "answer"

    def _build(self) -> StateGraph:
        g = StateGraph(AgentState)
        g.add_node("start_turn", self._start_turn)
        g.add_node("remember", self._remember)
        g.add_node("retrieve", self._retrieve)
        g.add_node("plan", self._plan)
        g.add_node("call_tool", self._call_tool)
        g.add_node("answer", self._answer)
        g.add_edge(START, "start_turn")
        g.add_edge("start_turn", "remember")
        g.add_edge("remember", "retrieve")
        g.add_edge("retrieve", "plan")
        g.add_conditional_edges("plan", self._route_after_plan, ["call_tool", "answer"])
        g.add_edge("call_tool", "plan")
        g.add_edge("answer", END)
        return g

    # ---- public API
    def ask(self, question: str, thread_id: str = "default") -> AgentReply:
        question = question.strip()
        if not question:
            return AgentReply(answer="Please ask a question.")
        trace = new_trace_id("chat-")
        with span(log, "doc_agent.turn", thread=thread_id):
            state = self.graph.invoke(
                {"question": question[:2000]},
                config={"configurable": {"thread_id": thread_id},
                        "recursion_limit": 4 + 2 * MAX_TOOL_STEPS + 4},
            )
        return AgentReply(
            answer=state["answer"],
            tool_calls=state.get("tool_calls", []),
            sources=[c["id"] for c in state.get("context", [])],
            trace_id=trace,
        )

    def profile(self, thread_id: str = "default") -> dict[str, Any]:
        snap = self.graph.get_state({"configurable": {"thread_id": thread_id}})
        return dict(snap.values.get("user_profile", {})) if snap and snap.values else {}
