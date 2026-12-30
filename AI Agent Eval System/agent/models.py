"""The model that plays the agent. Set AGENT_MODEL to try another one."""

import os

import env  # noqa: F401  (loads the keys)
from langchain.chat_models import init_chat_model
from langchain_core.rate_limiters import InMemoryRateLimiter

from evalx.gemini import CALL_TIMEOUT_SECONDS, SECONDS_BETWEEN_CALLS

AGENT_MODEL = os.getenv("AGENT_MODEL") or "google_genai:gemini-3.5-flash-lite"

model = init_chat_model(
    AGENT_MODEL,
    timeout=CALL_TIMEOUT_SECONDS,
    # Keeps within the free tier's requests per minute.
    rate_limiter=InMemoryRateLimiter(requests_per_second=1 / SECONDS_BETWEEN_CALLS),
)
