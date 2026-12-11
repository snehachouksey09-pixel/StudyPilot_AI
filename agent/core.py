"""Core AI Agent loop for StudyPilot AI using Google Gemini API."""

import re
from typing import Any
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from config import DEFAULT_MODEL, MAX_AGENT_STEPS, SYSTEM_PROMPT
from tools.registry import execute_tool, get_gemini_tools


_KEY_PATTERN = re.compile(r"(AQ\.[A-Za-z0-9._-]+|AIza[A-Za-z0-9_-]+)")


def _redact_secrets(text: str, secret: str = "") -> str:
    """Remove any API key or token pattern from error text."""
    cleaned = str(text)
    if secret:
        cleaned = cleaned.replace(secret, "[REDACTED]")
    cleaned = _KEY_PATTERN.sub("[REDACTED]", cleaned)
    return cleaned


def extract_api_error_info(exc: Exception, secret: str = "") -> dict[str, Any]:
    """Capture HTTP status, API status, and sanitized message from an exception."""
    http_status = getattr(exc, "code", None)
    if http_status is None and getattr(exc, "response", None) is not None:
        http_status = getattr(exc.response, "status_code", None)

    api_status = getattr(exc, "status", None)
    raw_message = getattr(exc, "message", None) or str(exc)

    return {
        "http_status": http_status,
        "api_status": api_status,
        "error_type": type(exc).__name__,
        "message": _redact_secrets(raw_message, secret),
    }


def sanitize_error(exc: Exception, secret: str = "") -> str:
    """Return a readable error string with any secret key redacted."""
    info = extract_api_error_info(exc, secret)
    if info["http_status"] is not None:
        status_part = f" ({info['api_status']})" if info["api_status"] else ""
        return f"HTTP {info['http_status']}{status_part} [{info['error_type']}]: {info['message']}"
    return f"{info['error_type']}: {info['message']}"


class StudyPilotAgent:
    """An AI Study Assistant Agent powered by Gemini with a manual tool-calling loop."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        vertexai: bool = False,
    ) -> None:
        cleaned_key = api_key.strip() if api_key else ""
        if not cleaned_key:
            raise ValueError("A Gemini API key is required to initialize StudyPilotAgent.")
        self._api_key = cleaned_key
        self.vertexai = vertexai
        # Explicitly control vertexai=False (Google AI Studio) vs True (Vertex Express Mode)
        # so environment flags cannot silently redirect the key to the wrong endpoint.
        self.client = genai.Client(api_key=cleaned_key, vertexai=vertexai)
        self.model = model

    def test_connection(self) -> dict[str, Any]:
        """Verify Gemini API authentication & model access without exposing the API key."""
        # 1. Test Google AI Studio (Gemini Developer API) endpoint first
        dev_client = genai.Client(api_key=self._api_key, vertexai=False)
        dev_auth_ok = False
        available_models: list[str] = []
        dev_error: dict[str, Any] | None = None

        try:
            pager = dev_client.models.list(config={"page_size": 5})
            for m in pager:
                if getattr(m, "name", None):
                    available_models.append(m.name.replace("models/", ""))
                if len(available_models) >= 5:
                    break
            dev_auth_ok = True
        except Exception as exc:
            dev_error = extract_api_error_info(exc, self._api_key)

        if dev_auth_ok:
            # Key authenticated with Gemini Developer API; now verify the selected model
            try:
                response = dev_client.models.generate_content(
                    model=self.model,
                    contents="Reply with exactly: OK",
                )
                reply_preview = (response.text or "").strip()
                return {
                    "ok": True,
                    "vertexai": False,
                    "endpoint": "Gemini Developer API (generativelanguage.googleapis.com)",
                    "http_status": 200,
                    "message": (
                        f"Connected to `{self.model}` via Gemini Developer API "
                        f"(response: {reply_preview or 'OK'})."
                    ),
                    "available_models": available_models,
                }
            except genai_errors.APIError as exc:
                err = extract_api_error_info(exc, self._api_key)
                hint = (
                    f" Sample models available to this key: {', '.join(available_models)}."
                    if available_models
                    else ""
                )
                return {
                    "ok": False,
                    "vertexai": False,
                    "endpoint": "Gemini Developer API (generativelanguage.googleapis.com)",
                    "http_status": err["http_status"],
                    "api_status": err["api_status"],
                    "message": (
                        f"API key authenticated (HTTP 200 on models.list), "
                        f"but model `{self.model}` failed: {sanitize_error(exc, self._api_key)}.{hint}"
                    ),
                    "available_models": available_models,
                }
            except Exception as exc:
                err = extract_api_error_info(exc, self._api_key)
                return {
                    "ok": False,
                    "vertexai": False,
                    "endpoint": "Gemini Developer API (generativelanguage.googleapis.com)",
                    "http_status": err["http_status"],
                    "api_status": err["api_status"],
                    "message": sanitize_error(exc, self._api_key),
                    "available_models": available_models,
                }

        # 2. If Gemini Developer API rejected the key (400/401/403), test Vertex AI Express Mode
        if dev_error and dev_error.get("http_status") in (400, 401, 403):
            vertex_client = genai.Client(api_key=self._api_key, vertexai=True)
            try:
                response = vertex_client.models.generate_content(
                    model=self.model,
                    contents="Reply with exactly: OK",
                )
                reply_preview = (response.text or "").strip()
                return {
                    "ok": True,
                    "vertexai": True,
                    "endpoint": "Vertex AI Express Mode (aiplatform.googleapis.com)",
                    "http_status": 200,
                    "message": (
                        f"Connected to `{self.model}` via Vertex AI Express Mode "
                        f"(response: {reply_preview or 'OK'})."
                    ),
                    "available_models": [],
                }
            except Exception as v_exc:
                v_err = extract_api_error_info(v_exc, self._api_key)
                return {
                    "ok": False,
                    "vertexai": False,
                    "endpoint": "Both Gemini Developer API and Vertex AI Express Mode failed",
                    "http_status": dev_error.get("http_status"),
                    "api_status": dev_error.get("api_status"),
                    "message": (
                        f"Gemini Developer API -> HTTP {dev_error.get('http_status')} "
                        f"({dev_error.get('api_status')}): {dev_error.get('message')}\n"
                        f"Vertex AI Express Mode -> HTTP {v_err.get('http_status')} "
                        f"({v_err.get('api_status')}): {v_err.get('message')}"
                    ),
                    "available_models": [],
                }

        return {
            "ok": False,
            "vertexai": False,
            "endpoint": "Gemini Developer API (generativelanguage.googleapis.com)",
            "http_status": dev_error.get("http_status") if dev_error else None,
            "api_status": dev_error.get("api_status") if dev_error else None,
            "message": (
                f"HTTP {dev_error.get('http_status')} ({dev_error.get('api_status')}): "
                f"{dev_error.get('message')}"
                if dev_error
                else "Unknown connection error."
            ),
            "available_models": [],
        }

    def _build_contents(
        self, user_message: str, chat_history: list[dict[str, Any]]
    ) -> list[types.Content]:
        """Convert Streamlit chat history + the new message into Gemini Content objects."""
        contents: list[types.Content] = []
        for msg in chat_history:
            # Gemini uses "user" and "model" as conversation roles
            role = "model" if msg["role"] == "assistant" else "user"
            contents.append(
                types.Content(
                    role=role,
                    parts=[types.Part.from_text(text=msg["content"])],
                )
            )

        contents.append(
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=user_message)],
            )
        )
        return contents

    def run(
        self, user_message: str, chat_history: list[dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        """Run the Agentic Loop: Reason -> Call Tool -> Observe -> Final Answer."""
        contents = self._build_contents(user_message, chat_history or [])
        tool_logs: list[dict[str, Any]] = []

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[get_gemini_tools()],
            # Disable automatic execution so we can log every tool step transparently
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=True
            ),
            temperature=0.4,
        )

        for step in range(1, MAX_AGENT_STEPS + 1):
            response = self.client.models.generate_content(
                model=self.model,
                contents=contents,
                config=config,
            )

            # If the model did not request any tool calls, we have the final answer
            if not response.function_calls:
                return {
                    "reply": response.text or "I could not generate a response. Please try again.",
                    "tool_logs": tool_logs,
                }

            # 1. Record the model's tool-call request in the conversation turns
            if response.candidates and response.candidates[0].content:
                contents.append(response.candidates[0].content)

            # 2. Execute each requested tool and collect results
            tool_response_parts: list[types.Part] = []
            for fc in response.function_calls:
                tool_name = fc.name
                tool_args = dict(fc.args) if fc.args else {}
                tool_result = execute_tool(tool_name, tool_args)

                tool_logs.append(
                    {
                        "step": step,
                        "tool": tool_name,
                        "args": tool_args,
                        "result": tool_result,
                    }
                )

                tool_response_parts.append(
                    types.Part.from_function_response(
                        name=tool_name,
                        response={"result": tool_result},
                    )
                )

            # 3. Feed tool results back to Gemini for observation and next step
            contents.append(types.Content(role="tool", parts=tool_response_parts))

        return {
            "reply": (
                "I reached the maximum reasoning steps for this request. "
                "Please try rephrasing or breaking your question into smaller parts."
            ),
            "tool_logs": tool_logs,
        }
