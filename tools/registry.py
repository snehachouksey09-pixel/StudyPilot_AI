"""Tool registry for StudyPilot AI.

This module connects:
1. Tool schemas (what Gemini sees so it knows when & how to call each tool)
2. Tool functions (the actual Python code executed by the agent)
"""

from typing import Any, Callable
from google.genai import types

from tools.starter_tools import calculate_math, get_current_datetime


# Maps tool names -> actual Python functions
TOOL_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "get_current_datetime": get_current_datetime,
    "calculate_math": calculate_math,
}


def get_gemini_tools() -> types.Tool:
    """Return all registered tools formatted for the Gemini API."""
    declarations = [
        types.FunctionDeclaration(
            name="get_current_datetime",
            description=(
                "Get the current local date, day of the week, and time. "
                "Use this when the student asks for today's date, day, time, "
                "or calculates days remaining until an exam."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={},
            ),
        ),
        types.FunctionDeclaration(
            name="calculate_math",
            description=(
                "Safely evaluate an arithmetic math expression using Python operators "
                "(+, -, *, /, //, %, **). Use this whenever exact numerical calculation is needed."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "expression": types.Schema(
                        type=types.Type.STRING,
                        description="A valid math expression, e.g. '(24 * 15) / 12 + 3**2'",
                    ),
                },
                required=["expression"],
            ),
        ),
    ]
    return types.Tool(function_declarations=declarations)


def execute_tool(tool_name: str, tool_args: dict[str, Any]) -> Any:
    """Look up and execute a registered tool by name."""
    func = TOOL_FUNCTIONS.get(tool_name)
    if func is None:
        return {"error": f"Unknown tool '{tool_name}'."}

    try:
        return func(**tool_args)
    except TypeError as exc:
        return {"error": f"Invalid arguments for '{tool_name}': {exc}"}
    except Exception as exc:
        return {"error": f"Tool '{tool_name}' failed: {exc}"}
