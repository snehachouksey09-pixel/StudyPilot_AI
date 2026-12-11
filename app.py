
"""Streamlit web interface for StudyPilot AI."""

import streamlit as st

from agent import StudyPilotAgent
from agent.core import sanitize_error
from config import (
    APP_ICON,
    APP_TITLE,
    AVAILABLE_MODELS,
    DEFAULT_MODEL,
    get_api_key,
)


def init_session_state():

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Hi! I'm **StudyPilot AI**, your personal "
                    "study assistant agent. Ask me any academic "
                    "doubt, or try asking for today's date or "
                    "a math calculation!"
                ),
                "tool_logs": [],
            }
        ]

    # Reset old or unavailable model
    if (
        "selected_model" not in st.session_state
        or st.session_state.selected_model not in AVAILABLE_MODELS
    ):
        st.session_state.selected_model = DEFAULT_MODEL

    if "api_key_input" not in st.session_state:
        st.session_state.api_key_input = ""

    if "use_vertexai" not in st.session_state:
        st.session_state.use_vertexai = False


def render_sidebar():

    with st.sidebar:

        st.title(f"{APP_ICON} {APP_TITLE}")
        st.caption("Your Intelligent AI Study Assistant Agent")
        st.divider()

        env_key = get_api_key()

        if env_key:
            st.success("Gemini API key loaded from .env")
            active_key = env_key

        else:
            st.warning("No GEMINI_API_KEY found in .env")

            st.text_input(
                "Enter Gemini API Key",
                type="password",
                key="api_key_input",
                help="Enter your Google AI Studio API key."
            )

            active_key = st.session_state.api_key_input.strip()

        st.session_state.selected_model = st.selectbox(
            "Gemini Model",
            options=AVAILABLE_MODELS,
            index=AVAILABLE_MODELS.index(
                st.session_state.selected_model
            ),
            key="model_selector"
        )

        if st.button("Test API Connection", use_container_width=True):

            if not active_key:
                st.error("Please enter your Gemini API key.")

            else:
                with st.spinner("Testing API connection..."):

                    try:
                        agent = StudyPilotAgent(
                            api_key=active_key,
                            model=st.session_state.selected_model,
                            vertexai=st.session_state.use_vertexai,
                        )

                        result = agent.test_connection()

                    except Exception as exc:
                        result = {
                            "ok": False,
                            "vertexai": False,
                            "http_status": None,
                            "message": sanitize_error(exc, active_key),
                        }

                if result["ok"]:
                    st.session_state.use_vertexai = result.get(
                        "vertexai", False
                    )
                    st.success(result["message"])

                else:
                    status_code = result.get("http_status")
                    status_label = (
                        f" (HTTP {status_code})"
                        if status_code else ""
                    )

                    st.error(
                        f"Connection failed{status_label}:\n\n"
                        f"{result['message']}"
                    )

        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = (
                st.session_state.messages[:1]
            )
            st.rerun()

        st.divider()

        st.subheader("Project Roadmap")

        st.markdown(
            "- ✅ **Step 1:** Core Agent + Chat UI\n"
            "- ⏳ **Step 2:** PDF Upload & Q&A (RAG)\n"
            "- ⏳ **Step 3:** Study Notes Generator\n"
            "- ⏳ **Step 4:** Interactive MCQ Quizzes\n"
            "- ⏳ **Step 5:** Personalized Study Plans"
        )

    return active_key


def render_tool_logs(tool_logs):

    if not tool_logs:
        return

    with st.expander(
        f"Agent Tool Activity ({len(tool_logs)} tool call(s))"
    ):

        for log in tool_logs:

            st.markdown(
                f"**Step {log['step']}** — "
                f"Called `{log['tool']}`"
            )

            st.json({
                "arguments": log["args"],
                "result": log["result"]
            })


def main():

    st.set_page_config(
        page_title=APP_TITLE,
        page_icon=APP_ICON,
        layout="centered"
    )

    init_session_state()

    api_key = render_sidebar()

    st.header(f"{APP_ICON} {APP_TITLE}")

    st.caption(
        "Step 1: Academic Doubt Solver & Tool-Using AI Agent"
    )

    # Display previous messages
    for msg in st.session_state.messages:

        with st.chat_message(msg["role"]):

            st.markdown(msg["content"])

            if msg["role"] == "assistant":
                render_tool_logs(msg.get("tool_logs", []))

    # Chat input
    user_prompt = st.chat_input(
        "Ask an academic doubt "
        "(e.g., Explain Newton's 2nd law)..."
    )

    if user_prompt:

        if not api_key:
            st.error("Please enter your Gemini API key.")
            return

        st.session_state.messages.append({
            "role": "user",
            "content": user_prompt
        })

        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):

            with st.spinner("StudyPilot AI is thinking..."):

                try:
                    agent = StudyPilotAgent(
                        api_key=api_key,
                        model=st.session_state.selected_model,
                        vertexai=st.session_state.use_vertexai,
                    )

                    history = st.session_state.messages[1:-1]

                    result = agent.run(
                        user_prompt,
                        chat_history=history
                    )

                    reply = result["reply"]
                    tool_logs = result["tool_logs"]

                except Exception as exc:

                    reply = (
                        "Sorry, I ran into an error: "
                        f"`{sanitize_error(exc, api_key)}`"
                    )

                    tool_logs = []

            st.markdown(reply)
            render_tool_logs(tool_logs)

        st.session_state.messages.append({
            "role": "assistant",
            "content": reply,
            "tool_logs": tool_logs,
        })


if __name__ == "__main__":
    main()
