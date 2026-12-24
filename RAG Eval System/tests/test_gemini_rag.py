"""RAG_1 on the real Gemini classes, with only the HTTP request replaced."""

import importlib
import json
import sys

import httpx2
import pytest
from conftest import WordEmbeddings
from test_cli import read_rows

from evalx.cli import main
from evalx.gemini import RETRY_WAITS

SEARCH = {"functionCall": {"name": "collecting_info", "args": {"query": "Where do penguins live?"}}}
ANSWER = {"text": json.dumps({"answer": "In the Southern Hemisphere."})}


def reply(part):
    return 200, {"candidates": [{"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}]}


def problem(code, message="no"):
    return code, {"error": {"code": code, "message": message, "status": "X"}}


class Google:
    """Answers like the Gemini API: one search, then the answer."""

    def __init__(self):
        self.requests = []
        # Replies to give first, before the normal ones.
        self.trouble = []

    def send(self, client, request, **kwargs):
        body = json.loads(request.content)
        self.requests.append((request.url.path, body))

        if self.trouble:
            next_reply = self.trouble.pop(0)
            if isinstance(next_reply, Exception):
                raise next_reply
            code, data = next_reply
        elif "mbedContent" in request.url.path:
            vectors = [
                {"values": WordEmbeddings().embed_query(r["content"]["parts"][0]["text"])}
                for r in body["requests"]
            ]
            code, data = 200, {"embeddings": vectors}
        else:
            searched = "functionResponse" in json.dumps(body["contents"])
            code, data = reply(ANSWER if searched else SEARCH)
        return httpx2.Response(code, json=data, request=request)

    def chats(self):
        return [body for path, body in self.requests if "generateContent" in path]


@pytest.fixture
def google(project, monkeypatch):
    fake = Google()
    monkeypatch.setenv("GOOGLE_API_KEY", "test")
    monkeypatch.setattr(httpx2.Client, "send", lambda self, request, **kw: fake.send(self, request, **kw))
    monkeypatch.setattr("evalx.gemini.SECONDS_BETWEEN_CALLS", 0.001)

    def forget():
        for name in [n for n in sys.modules if n.split(".")[0] == "RAG_1"]:
            del sys.modules[name]

    forget()
    fake.waits = []
    monkeypatch.setattr(importlib.import_module("RAG_1.retry"), "sleep", fake.waits.append)
    yield fake
    forget()


@pytest.mark.parametrize("label, k", [("v1", 3), ("v2", 1), ("v3", 2)])
def test_every_version_answers_with_gemini(google, project, label, k):
    assert main(["run", label, "--yes"]) == 0

    [row, *_] = read_rows(project / f"reruns/{label} (k{k})/results{label[1]}.jsonl")
    assert row["actual_answer"] == "In the Southern Hemisphere."
    assert len(row["context"]) == k

    search, answer = google.chats()[:2]
    assert search["tools"][0]["functionDeclarations"][0]["name"] == "collecting_info"
    assert all(chunk[:40] in json.dumps(answer) for chunk in row["context"])


def test_documents_and_questions_are_embedded_differently(google):
    main(["run", "v2", "--yes"])

    kinds = [body["requests"][0]["taskType"] for path, body in google.requests if "mbedContent" in path]
    assert kinds == ["RETRIEVAL_DOCUMENT"] + ["RETRIEVAL_QUERY"] * 3


@pytest.mark.parametrize(
    "trouble", [problem(429, "PerMinute"), problem(503), httpx2.ReadTimeout("slow")]
)
def test_passing_trouble_is_retried(google, project, trouble):
    import RAG_1.agent as agent

    google.trouble = [trouble]
    result = agent.ask("Where do penguins live?", k=1)

    assert google.waits == [RETRY_WAITS[0]]
    # The failed attempt leaves nothing behind.
    assert len(result["searches"]) == 1


def test_daily_limit_stops_and_the_run_resumes(google, project, capsys):
    import RAG_1.agent as agent

    agent.ask("warm up", k=1)
    google.trouble = [reply(SEARCH), problem(429, "GenerateRequestsPerDayPerProject")]
    assert main(["run", "v2", "--yes"]) == 1
    assert "daily limit" in capsys.readouterr().err
    assert google.waits == []

    assert main(["run", "v2", "--yes"]) == 0
    assert len(read_rows(project / "reruns/v2 (k1)/results2.jsonl")) == 3


def test_a_refused_request_is_not_retried(google, project, capsys):
    google.trouble = [problem(400, "bad key")]

    assert main(["run", "v2", "--yes"]) == 1
    assert "bad key" in capsys.readouterr().err
    assert google.waits == []
