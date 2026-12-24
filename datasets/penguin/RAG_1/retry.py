"""Waits out Gemini's short problems, and stops cleanly at its daily limit."""

from time import sleep

from google.genai.errors import APIError
from langchain_google_genai._common import GoogleGenerativeAIError

from evalx.config import EvalxError
from evalx.gemini import CONNECTION_ERRORS, RETRY_WAITS


def http_code(error):
    # LangChain wraps Google's error, which is the one that holds the code.
    for e in (error, error.__cause__):
        if isinstance(e, APIError):
            return e.code
    return None


def is_connection_problem(error):
    return any(isinstance(e, CONNECTION_ERRORS) for e in (error, error.__cause__))


def with_retries(call, model):
    """Run call(), and run it again from the start after a passing problem."""
    for wait in (*RETRY_WAITS, None):
        try:
            return call()
        except (GoogleGenerativeAIError, APIError, *CONNECTION_ERRORS) as error:
            code = http_code(error)

            if code == 429 and "PerDay" in str(error):
                raise EvalxError(
                    f"Gemini's daily limit for {model} is used up. Finished answers "
                    "are saved. Run the same command again after the limit resets "
                    "(midnight Pacific time)."
                ) from error

            passing = is_connection_problem(error) or (
                code is not None and (code == 429 or code >= 500)
            )
            if wait is None or not passing:
                raise EvalxError(f"Gemini request to {model} failed: {error}") from error

            print(f"Gemini: {code or type(error).__name__}. Trying again in {wait} seconds.", flush=True)
            sleep(wait)
