"""The judge that scores the agent. Set JUDGE_MODEL to try another one."""

import os

DEFAULT_JUDGE = "gemini-3.5-flash-lite"


def judge_name():
    return os.getenv("JUDGE_MODEL") or DEFAULT_JUDGE


def make_judge():
    """A Gemini judge that keeps to the free limits, or the name of an OpenAI model."""
    name = judge_name()
    if not name.startswith("gemini-"):
        return name

    from evalx.gemini import PacedGemini

    return PacedGemini(model=name)
