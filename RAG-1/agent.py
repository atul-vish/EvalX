from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage

try:
    from . import tools as tl
    from .objects import Answer
    from .prompts import system_agent_prompt
    from .tools import collecting_info
except ImportError:
    import tools as tl
    from objects import Answer
    from prompts import system_agent_prompt
    from tools import collecting_info

llm = ChatOpenAI(model="gpt-4o", temperature=0)

agent = create_agent(
    model=llm,
    tools=[collecting_info],
    system_prompt=system_agent_prompt,
    response_format=Answer,
)


def ask(question) -> dict:
    """Answer the user's question about the pdf"""

    tl.last_retrieved_context = []

    result = agent.invoke({"messages": [HumanMessage(content=question)]})

    structured_response = result["structured_response"]

    return {
        "answer": structured_response.answer,
        "context": structured_response.context,
    }
