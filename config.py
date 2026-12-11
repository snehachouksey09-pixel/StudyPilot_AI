
"""Central configuration and settings for StudyPilot AI."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Project root directory
BASE_DIR = Path(__file__).resolve().parent

# Load .env from the project root
ENV_FILE = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_FILE, override=True)

APP_TITLE = "StudyPilot AI"
APP_ICON = "🎓"

# Available Gemini models
AVAILABLE_MODELS = [
    "gemini-3.5-flash-lite",
]

DEFAULT_MODEL = "gemini-3.5-flash-lite"

MAX_AGENT_STEPS = 5

SYSTEM_PROMPT = """You are StudyPilot AI, an intelligent, encouraging AI Study Assistant Agent for students.

Your job is to help students learn clearly and effectively:
1. Solve academic doubts step-by-step in simple, easy-to-understand language.
2. Ask clarifying questions or check understanding when helpful.
3. Use your available tools whenever a task needs real-time info, exact calculations, or specialized actions.

Keep explanations structured with headings, bullet points, or examples.
"""

def get_api_key() -> str:
    """Return the Gemini API key."""
    return os.getenv("GEMINI_API_KEY", "").strip()
