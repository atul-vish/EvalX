"""Offline stand-ins for Gemini, so the tests never need a key or cost money.

Everything else is real: the PDF, the vector store, the LangChain agent loop,
the search tool and the DeepEval metrics.
"""

import hashlib
import importlib
import os
import re
import shutil
import socket
import sys
from pathlib import Path

os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "1"

import pytest
from deepeval.models import DeepEvalBaseLLM
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

ROOT = Path(__file__).resolve().parent.parent
PENGUIN = ROOT / "datasets" / "penguin"
COMPANY = ROOT / "datasets" / "company_policy"
sys.path.insert(0, str(PENGUIN))

MODEL_WRITTEN_CONTEXT = "CONTEXT THE MODEL WROTE ITSELF"


class WordEmbeddings(Embeddings):
    """Bag-of-words vectors: texts that share words are similar."""

    def __init__(self, *args, **kwargs):
        pass

    def embed_query(self, text):
        vector = [0.0] * 256
        for word in re.findall(r"[a-z]+", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 256] += 1.0
        return vector

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


class ScriptedChat(BaseChatModel):
    """Runs one search per query in `queries`, then gives its final answer."""

    queries: list = ["Where do penguins live?"]
    seen: list = []

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        searches = [m for m in messages if isinstance(m, ToolMessage)]
        self.seen = [m.content for m in searches]

        if len(searches) < len(self.queries):
            name, args = "collecting_info", {"query": self.queries[len(searches)]}
        else:
            name = "Answer"
            args = {"answer": "An answer.", "context": MODEL_WRITTEN_CONTEXT}

        call = {"name": name, "args": args, "id": f"call_{len(searches)}"}
        message = AIMessage(content="", tool_calls=[call])
        return ChatResult(generations=[ChatGeneration(message=message)])


class FakeJudge(DeepEvalBaseLLM):
    """Records the prompts DeepEval sends to the judge and returns passes."""

    REPLIES = {
        "Truths": {"truths": ["t"]},
        "Claims": {"claims": ["c"]},
        "Statements": {"statements": ["s"]},
        "Steps": {"steps": ["compare"]},
        "ReasonScore": {"reason": "r", "score": 10},
        "Verdicts": {"verdicts": [{"verdict": "yes"}]},
        "ContextualRelevancyVerdicts": {
            "verdicts": [{"statement": "s", "verdict": "yes"}]
        },
    }

    def __init__(self):
        self.prompts = {}
        super().__init__("fake-judge")

    def load_model(self):
        return self

    def get_model_name(self):
        return "fake-judge"

    def generate(self, prompt, schema=None):
        self.prompts.setdefault(schema.__name__, []).append(prompt)
        return schema(**self.REPLIES.get(schema.__name__, {"reason": "r"}))

    async def a_generate(self, prompt, schema=None):
        return self.generate(prompt, schema)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a test tried to use the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    for key in ("OPENAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture(autouse=True)
def no_real_key(monkeypatch, tmp_path):
    # evalx changes both variables. Setting them here restores them after the test.
    monkeypatch.setenv("GOOGLE_API_KEY", "not-a-real-key")
    monkeypatch.setenv("DEEPEVAL_DISABLE_DOTENV", "1")
    monkeypatch.setattr("evalx.keys.RAG_ENV", tmp_path / "missing" / ".env")


CONFIG = """
[versions]
v1 = { retriever_k = 3 }
v2 = { retriever_k = 1 }
v3 = { retriever_k = 2 }
"""


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A throwaway EvalX folder with three questions, as the current folder."""
    shutil.copytree(PENGUIN / "RAG_1", tmp_path / "RAG_1")
    shutil.copytree(PENGUIN / "pdfs", tmp_path / "pdfs")
    shutil.copytree(PENGUIN / "versions", tmp_path / "versions")

    questions = (PENGUIN / "eval_dataset.jsonl").read_text("utf-8").splitlines()[:3]
    (tmp_path / "eval_dataset.jsonl").write_text("\n".join(questions), "utf-8")
    (tmp_path / "evalx.toml").write_text(CONFIG, "utf-8")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    return tmp_path


@pytest.fixture
def rag(project, monkeypatch):
    """The real RAG_1.agent module, with only the Gemini classes replaced."""
    monkeypatch.setattr("langchain_google_genai.GoogleGenerativeAIEmbeddings", WordEmbeddings)
    monkeypatch.setattr("langchain_google_genai.ChatGoogleGenerativeAI", lambda **kw: ScriptedChat())

    for name in [n for n in sys.modules if n.split(".")[0] == "RAG_1"]:
        monkeypatch.delitem(sys.modules, name)

    yield importlib.import_module("RAG_1.agent")

    for name in [n for n in sys.modules if n.split(".")[0] == "RAG_1"]:
        del sys.modules[name]


@pytest.fixture
def judge(monkeypatch):
    """The real DeepEval metrics, with only the judge model replaced."""
    from evalx import score

    fake = FakeJudge()
    monkeypatch.setattr(score, "make_judge", lambda model_name: fake)
    return fake


@pytest.fixture
def pdf_chunks():
    from RAG_1.file_reader import extract_paragraphs

    return extract_paragraphs(PENGUIN / "pdfs" / "Penguins_ACL.pdf")
