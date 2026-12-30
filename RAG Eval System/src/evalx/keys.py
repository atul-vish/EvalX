"""Each evaluation system uses only the key in its own folder's .env."""

import os
from pathlib import Path

from dotenv import dotenv_values

RAG_ENV = Path(__file__).resolve().parents[2] / ".env"


def load_keys(env_file):
    """Load env_file and no other. Return whether it has a Google key."""
    # Otherwise DeepEval also reads the .env of the folder a command runs from.
    os.environ["DEEPEVAL_DISABLE_DOTENV"] = "1"

    # A key left over from anywhere else must not be used by mistake.
    for name in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"):
        os.environ.pop(name, None)

    values = {name: value for name, value in dotenv_values(env_file).items() if value}
    os.environ.update(values)

    # Google's libraries accept both names. Keep one, so they can't disagree.
    key = values.get("GOOGLE_API_KEY") or values.get("GEMINI_API_KEY")
    if key:
        os.environ["GOOGLE_API_KEY"] = key
        os.environ.pop("GEMINI_API_KEY", None)
    return bool(key)
