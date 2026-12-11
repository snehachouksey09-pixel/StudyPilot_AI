"""Starter tools to demonstrate how the AI Agent chooses and runs Python functions.

In upcoming steps, we will add PDF search, notes generation, MCQ quizzes,
and study plan tools alongside these starter tools.
"""

import ast
import operator
from datetime import datetime


# Safe math operators supported by calculate_math
_SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_ast_node(node: ast.AST) -> float:
    """Safely evaluate a basic arithmetic AST node without using eval()."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPERATORS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        return _SAFE_OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPERATORS:
        operand = _eval_ast_node(node.operand)
        return _SAFE_OPERATORS[type(node.op)](operand)
    raise ValueError("Unsupported expression. Only basic arithmetic (+, -, *, /, //, %, **) is allowed.")


def get_current_datetime() -> dict:
    """Get the current local date, day of week, and time."""
    now = datetime.now()
    return {
        "date": now.strftime("%Y-%m-%d"),
        "day_of_week": now.strftime("%A"),
        "time": now.strftime("%H:%M:%S"),
    }


def calculate_math(expression: str) -> dict:
    """Safely evaluate a math expression (e.g., '(24 * 15) / 12 + 3**2')."""
    try:
        parsed = ast.parse(expression.strip(), mode="eval")
        result = _eval_ast_node(parsed.body)
        return {"expression": expression, "result": result}
    except ZeroDivisionError:
        return {"expression": expression, "error": "Cannot divide by zero."}
    except Exception as exc:
        return {"expression": expression, "error": str(exc)}
