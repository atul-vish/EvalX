from .prompts import system_agent_prompt
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_google_genai import ChatGoogleGenerativeAI
from evalx.gemini import CALL_TIMEOUT_SECONDS, SECONDS_BETWEEN_CALLS
from .retry import with_retries
from .tools import make_search_tool
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from .objects import Answer

ANSWER_MODEL = "gemini-3.5-flash-lite"

# Flash-Lite has no temperature setting, so a repeated run can word things differently.
llm = ChatGoogleGenerativeAI(
    model=ANSWER_MODEL,
    timeout=CALL_TIMEOUT_SECONDS,
    max_retries=1,  # with_retries does the retrying
    rate_limiter=InMemoryRateLimiter(requests_per_second=1 / SECONDS_BETWEEN_CALLS),
)


def ask(question, k: int) -> dict:
    """Answer the user's question about the pdf, retrieving k chunks per search.

    `context` is the retrieved text itself: every distinct chunk the model was
    shown, in the order it saw them. It can hold more than k chunks when the
    model searches more than once; `searches` shows each search separately.
    """

    return with_retries(lambda: ask_once(question, k), ANSWER_MODEL)


def ask_once(question, k: int) -> dict:
    searches = []

    agent = create_agent(
        model=llm,
        tools=[make_search_tool(k, searches)],
        system_prompt=system_agent_prompt,
        response_format=Answer,
    )

    result = agent.invoke({"messages": [HumanMessage(content=question)]})

    chunks = [chunk for search in searches for chunk in search["chunks"]]

    return {
        "answer": result["structured_response"].answer,
        "context": list(dict.fromkeys(chunks)),
        "searches": searches,
    }


# print(ask("what is the diet of Penguins", k=3))
