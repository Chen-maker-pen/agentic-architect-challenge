"""Tools the agent can choose to call.

The calculator evaluates arithmetic by walking a whitelisted Python AST. It
never calls ``eval``, so input such as ``__import__('os')`` is rejected, and
exponent / result size limits stop "denial of service" inputs like ``9**9**9``.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Callable
from dataclasses import dataclass

_BIN: dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY: dict[type, Callable[[float], float]] = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS: dict[str, Callable[..., float]] = {
    "round": round, "abs": abs, "min": min, "max": max, "sqrt": math.sqrt,
}
MAX_EXPONENT = 100
MAX_ABS_RESULT = 1e15
MAX_EXPR_LEN = 200


class ToolError(ValueError):
    pass


def calculate(expression: str) -> float:
    # "^" means power for most people; "1,000" is a thousands separator (but keep the
    # comma in "round(x, 2)").
    expr = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expression.strip().replace("^", "**"))
    if not expr or len(expr) > MAX_EXPR_LEN:
        raise ToolError("expression is empty or too long")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"not a valid arithmetic expression: {expression!r}") from exc
    result = _eval(tree.body)
    if isinstance(result, float) and (math.isnan(result) or math.isinf(result)):
        raise ToolError("result is not a finite number")
    if abs(result) > MAX_ABS_RESULT:
        raise ToolError("result too large")
    return round(result, 6) if isinstance(result, float) else result


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise ToolError("exponent too large")
        try:
            return _BIN[type(node.op)](left, right)
        except ZeroDivisionError as exc:
            raise ToolError("division by zero") from exc
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id in _FUNCS and not node.keywords:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ToolError(f"unsupported syntax: {type(node).__name__}")


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    run: Callable[[str], str]


def _calculator_tool(arg: str) -> str:
    value = calculate(arg)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return f"{arg} = {value}"


TOOLS: dict[str, Tool] = {
    "calculator": Tool(
        name="calculator",
        description=(
            "Evaluates an arithmetic expression, e.g. '12 * 15 * 12 * 0.85'. "
            "Use ONLY when the answer needs a calculation that is not written in the "
            "document. Supports + - * / ** % ( ) round abs min max sqrt."
        ),
        run=_calculator_tool,
    ),
}
