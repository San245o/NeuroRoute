"""Restricted AST-based arithmetic calculator component."""

from __future__ import annotations

import ast
import json
import math
import operator
from dataclasses import dataclass
from typing import Any, Callable

from neuroroute.contracts import EvidenceItem
from neuroroute.providers.base import GenerationRequest, GenerationResult, Provider


MAX_EXPRESSION_LENGTH = 512
MAX_AST_NODES = 128
MAX_EXPONENT = 100.0
MAX_MAGNITUDE = 1e18

_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_ALLOWED_FUNCS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
}


class CalculationError(ValueError):
    """Raised when an arithmetic expression is invalid, unsafe, or out of bounds."""


@dataclass(frozen=True)
class CalculationOutput:
    expression: str
    normalized_expression: str
    result: float | int


def _check_number(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CalculationError("Only real numeric values are permitted.")
    if not math.isfinite(value):
        raise CalculationError("Non-finite calculation result.")
    if abs(value) > MAX_MAGNITUDE:
        raise CalculationError(f"Numeric magnitude exceeds limit ({MAX_MAGNITUDE:g}).")
    return value


def _eval_node(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise CalculationError(f"Unsupported constant: {node.value!r}")
        return _check_number(node.value)

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise CalculationError(f"Unsupported unary operator: {type(node.op).__name__}")
        return _check_number(op_fn(_eval_node(node.operand)))

    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > MAX_EXPONENT:
                raise CalculationError(f"Exponent exceeds bound ({MAX_EXPONENT:g}).")
            if left == 0 and right < 0:
                raise CalculationError("Zero cannot be raised to a negative power.")
            result = left**right
            if isinstance(result, complex):
                raise CalculationError("Complex arithmetic results are not permitted.")
            return _check_number(result)

        op_fn = _BINARY_OPS.get(type(node.op))
        if op_fn is None:
            raise CalculationError(f"Unsupported binary operator: {type(node.op).__name__}")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise CalculationError("Division by zero.")
        return _check_number(op_fn(left, right))

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCS:
            raise CalculationError("Only abs, round, min, and max functions are permitted.")
        if node.keywords:
            raise CalculationError("Keyword arguments are not permitted in calculator calls.")
        args = [_eval_node(arg) for arg in node.args]
        if not args:
            raise CalculationError("Function call requires at least one argument.")
        if node.func.id == "round" and len(args) > 2:
            raise CalculationError("round() accepts 1 or 2 arguments.")
        if node.func.id == "round" and len(args) == 2:
            if not isinstance(args[1], int):
                raise CalculationError("round() precision must be an integer.")
            return _check_number(round(args[0], args[1]))
        if node.func.id == "abs" and len(args) != 1:
            raise CalculationError("abs() accepts exactly 1 argument.")
        return _check_number(_ALLOWED_FUNCS[node.func.id](*args))

    raise CalculationError(f"Disallowed AST construct: {type(node).__name__}")


def evaluate_expression(expression: str) -> CalculationOutput:
    """Safely parse and evaluate a bounded arithmetic expression."""
    cleaned = expression.strip()
    if not cleaned:
        raise CalculationError("Expression must not be empty.")
    if len(cleaned) > MAX_EXPRESSION_LENGTH:
        raise CalculationError(
            f"Expression length {len(cleaned)} exceeds maximum {MAX_EXPRESSION_LENGTH}."
        )

    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise CalculationError(f"Invalid arithmetic syntax: {exc.msg}") from exc

    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > MAX_AST_NODES:
        raise CalculationError(
            f"Expression AST node count {node_count} exceeds maximum {MAX_AST_NODES}."
        )

    result = _eval_node(tree)
    normalized = ast.unparse(tree.body)
    return CalculationOutput(
        expression=cleaned,
        normalized_expression=normalized,
        result=result,
    )


async def extract_expression_with_model(
    *,
    prompt: str,
    evidence: list[EvidenceItem],
    provider: Provider,
    max_output_tokens: int,
    timeout_seconds: float,
) -> tuple[str | None, GenerationResult]:
    """Extract a pure Python arithmetic expression for a word/policy problem via a provider."""
    ev_lines = [f"[{e.evidence_id}] {e.text}" for e in evidence]
    ev_block = "\n".join(ev_lines) if ev_lines else "No external evidence."

    req = GenerationRequest(
        system=(
            "Translate the quantitative question and evidence into a single pure arithmetic expression "
            "using only numbers and +, -, *, /, //, %, **, parentheses, abs, round, min, max. "
            'Return strict JSON: {"expression": "<expr or null>"}. '
            "Return null if required quantities are missing or the task is non-arithmetic."
        ),
        user=f"Question:\n{prompt}\n\nEvidence:\n{ev_block}",
        max_output_tokens=max_output_tokens,
        timeout_seconds=timeout_seconds,
        temperature=0.0,
    )
    gen = await provider.generate(req)
    cleaned = gen.text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.startswith("json"):
            cleaned = cleaned[4:].strip()
    try:
        parsed: dict[str, Any] = json.loads(cleaned)
        expr = parsed.get("expression")
        if isinstance(expr, str) and expr.strip() and expr.strip().lower() != "null":
            return expr.strip(), gen
    except Exception:
        pass
    return None, gen
