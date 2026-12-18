import pytest

from agentic.common.llm import OfflineLLM
from agentic.doc_agent.agent import MAX_TOOL_STEPS, DocAgent, extract_name
from agentic.doc_agent.tools import ToolError, calculate
from fakes import FakeLLM


@pytest.mark.parametrize("expr,expected", [
    ("2 + 3 * 4", 14), ("(2 + 3) * 4", 20), ("12 * 15 * 12 * 0.85", 1836.0),
    ("2 ^ 10", 1024), ("round(10 / 3, 2)", 3.33), ("1,000 * 2", 2000), ("-5 + abs(-2)", -3),
])
def test_calculator(expr, expected):
    assert calculate(expr) == expected


@pytest.mark.parametrize("expr", [
    "__import__('os').system('ls')", "open('x')", "9 ** 9 ** 9", "1 / 0", "a + 1", "", "2 +",
])
def test_calculator_rejects_unsafe_or_invalid(expr):
    with pytest.raises(ToolError):
        calculate(expr)


@pytest.mark.parametrize("text,name", [
    ("Hi, my name is Tay", "Tay"), ("call me alex please", "Alex"), ("I'm Sam.", "Sam"),
    ("I'm interested in Pro", None), ("what is the price?", None),
])
def test_name_extraction(text, name):
    assert extract_name(text) == name


def test_remembers_name_across_turns_offline():
    agent = DocAgent(llm=OfflineLLM())
    agent.ask("Hello, my name is Tay", thread_id="t1")
    agent.ask("What does the Pro plan cost?", thread_id="t1")
    assert "Tay" in agent.ask("What's my name?", thread_id="t1").answer
    assert agent.profile("t1") == {"name": "Tay"}
    # A different conversation does not leak memory.
    assert "haven't told me" in agent.ask("What's my name?", thread_id="t2").answer


def plan(action, expr=None, name=None):
    return {"thought": "t", "action": action, "tool_input": expr,
            "profile_update": {"name": name}}


def test_document_question_does_not_call_tool():
    llm = FakeLLM(json={"Plan": [plan("answer")]}, text=["Pro costs $12 per user per month."])
    reply = DocAgent(llm=llm).ask("How much is the Pro plan?")
    assert reply.tool_calls == [] and "12" in reply.answer
    assert "sample_document" in reply.sources[0]


def test_calculation_question_calls_tool_then_answers():
    llm = FakeLLM(json={"Plan": [plan("calculator", "12 * 15 * 12 * 0.85"), plan("answer")]},
                  text=["About $1,836 per year."])
    reply = DocAgent(llm=llm).ask("Annual cost of Pro for 15 users with the discount?")
    assert reply.tool_calls == [{"tool": "calculator", "input": "12 * 15 * 12 * 0.85",
                                 "output": "12 * 15 * 12 * 0.85 = 1836", "why": "t"}]
    # The answer step saw the tool result.
    answer_prompt = [p for k, p in llm.calls if k == "text"][0]
    assert "= 1836" in answer_prompt


def test_tool_error_is_fed_back_not_raised():
    llm = FakeLLM(json={"Plan": [plan("calculator", "1/0"), plan("answer")]}, text=["oops"])
    reply = DocAgent(llm=llm).ask("divide by zero")
    assert reply.tool_calls[0]["output"].startswith("ERROR")


def test_tool_loop_is_bounded():
    llm = FakeLLM(json={"Plan": [plan("calculator", "1+1")]}, text=["done"])
    reply = DocAgent(llm=llm).ask("loop forever")
    assert len(reply.tool_calls) == MAX_TOOL_STEPS and reply.answer == "done"


def test_llm_name_memory_via_planner():
    llm = FakeLLM(json={"Plan": [plan("answer", name="Chit")]}, text=["Hi!"])
    agent = DocAgent(llm=llm)
    agent.ask("people call me by my nickname Chit", thread_id="x")
    assert agent.profile("x")["name"] == "Chit"


def test_offline_planner_solves_cost_question_from_document():
    agent = DocAgent(llm=OfflineLLM())
    reply = agent.ask("How much would the Pro plan cost per year for 15 users if we pay annually?")
    assert reply.tool_calls[0]["input"] == "12 * 15 * 12 * 0.85"
    assert "$1,836" in reply.answer and "15% discount" in reply.answer


def test_offline_planner_monthly_cost_without_discount():
    reply = DocAgent(llm=OfflineLLM()).ask("What does Enterprise cost for 8 users?")
    assert reply.tool_calls[0]["input"] == "20 * 8" and "$160" in reply.answer


def test_offline_answer_is_about_the_plan_asked():
    reply = DocAgent(llm=OfflineLLM()).ask("What does the Pro plan include?")
    assert "Pro plan costs $12" in reply.answer and "version history" in reply.answer
    assert "Starter" not in reply.answer and reply.tool_calls == []
