"""A Gemini judge that keeps within the free tier's request limits."""

import os
import time

import httpx
import httpx2
from deepeval.models import GeminiModel
from google.genai import errors

from .config import EvalxError

# About 13 requests a minute. The free tier is reported to allow 15.
SECONDS_BETWEEN_CALLS = 4.5

# Waits before trying again after a per-minute limit or a server error.
RETRY_WAITS = (15, 30, 60)

# One call that takes longer than this is given up and tried again.
CALL_TIMEOUT_SECONDS = 60

# google-genai uses httpx2, or httpx when a client is passed to it.
CONNECTION_ERRORS = (httpx.TransportError, httpx2.TransportError)

# DeepEval stops an answer after 180 seconds, which the pauses above can exceed.
ANSWER_TIMEOUT_SECONDS = 1800


class PacedGemini(GeminiModel):
    _last_call = float("-inf")
    # For the last reply, without the time spent waiting for the free limit.
    last_seconds = last_tokens = None

    def __init__(self, **kwargs):
        os.environ.setdefault(
            "DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE", str(ANSWER_TIMEOUT_SECONDS)
        )
        super().__init__(
            http_options={"timeout": CALL_TIMEOUT_SECONDS * 1000}, **kwargs
        )

    def _token_cost(self, response):
        usage = getattr(response, "usage_metadata", None)
        self.last_tokens = getattr(usage, "total_token_count", None)
        return super()._token_cost(response)

    def generate(self, prompt, schema=None, audio=None):
        for wait in (*RETRY_WAITS, None):
            pause = self._last_call + SECONDS_BETWEEN_CALLS - time.monotonic()
            if pause > 0:
                time.sleep(pause)
            self._last_call = time.monotonic()

            try:
                reply, cost = super().generate(prompt, schema, audio)
                self.last_seconds = round(time.monotonic() - self._last_call, 2)
            except errors.APIError as error:
                if error.code == 429 and "PerDay" in str(error):
                    raise EvalxError(
                        f"Gemini's daily limit for {self.name} is used up. Finished "
                        "scores are saved. Run the same command again after the "
                        "limit resets (midnight Pacific time)."
                    ) from error
                if wait is None or not (error.code == 429 or error.code >= 500):
                    raise EvalxError(
                        f"Gemini refused the request: {error.code} {error.message}"
                    ) from error
                problem = f"error {error.code}"
            except CONNECTION_ERRORS as error:
                if wait is None:
                    raise EvalxError(
                        f"Gemini could not be reached: {type(error).__name__}"
                    ) from error
                problem = type(error).__name__
            else:
                # The SDK gives None when a reply does not match the schema.
                if reply is not None:
                    return reply, cost
                if wait is None:
                    raise EvalxError("Gemini kept sending replies that cannot be read.")
                problem = "unreadable reply"

            print(f"Gemini: {problem}. Trying again in {wait} seconds.", flush=True)
            time.sleep(wait)
