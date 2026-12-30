"""The playground's agent, in a process of its own. evalx_web.py starts it.

It reads one JSON request per line and writes one JSON reply per line. It is a
separate process because the agent uses the key in its own folder, and its module
names (agent, tools, prompts) are also used by RAGs.
"""

import json
import os
import sys
import time
from pathlib import Path
from uuid import uuid4


def turn(agent, threads, request):
    """Send one customer message. Return the answer and the tools this turn used."""
    thread = request.get("thread")
    if thread and thread not in threads:
        return {"error": "That conversation is gone. Start a new one."}
    thread = thread or str(uuid4())
    os.environ["REFUND_TODAY"] = request["today"]

    start = time.monotonic()
    response = agent.invoke(
        {"messages": [{"role": "user", "content": request["message"]}]},
        # practice: trying the agent out must not use up anyone's real refunds
        config={"configurable": {"thread_id": thread, "practice": True}},
    )
    threads.add(thread)

    messages = response["messages"]
    last = max(i for i, m in enumerate(messages) if m.type == "human")
    results = {m.tool_call_id: str(m.content) for m in messages[last:] if m.type == "tool"}
    tools = [
        {"name": call["name"], "args": call["args"], "result": results.get(call["id"])}
        for m in messages[last:]
        for call in getattr(m, "tool_calls", None) or []
        # Some models return the structured answer as a tool call. It is not one.
        if call["name"] != "Answer"
    ]
    reply = response["structured_response"]
    return {
        "thread": thread,
        "answer": reply.answer,
        "open": reply.conversation,
        "tools": tools,
        "seconds": round(time.monotonic() - start, 1),
    }


def main():
    replies = sys.stdout
    sys.stdout = sys.stderr  # Anything the agent prints must not look like a reply.
    sys.path.insert(0, str(Path(sys.argv[1]) / "agent"))
    threads = set()

    for line in sys.stdin:
        try:
            from agent import agent

            reply = turn(agent, threads, json.loads(line))
        except Exception as error:  # A model or a tool can fail in its own ways.
            print(f"Agent playground: {type(error).__name__}: {error}", flush=True)
            limit = any(word in str(error).lower() for word in ("429", "quota", "exhausted"))
            reply = {
                "error": "The model's usage limit was reached. Try again later."
                if limit
                else "The agent failed. The terminal running EvalX shows why."
            }
        print(json.dumps(reply), file=replies, flush=True)


if __name__ == "__main__":
    main()
