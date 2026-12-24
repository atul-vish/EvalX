"""ask() must report the text the retriever returned, for the K it was given."""

import pytest
from conftest import MODEL_WRITTEN_CONTEXT


@pytest.mark.parametrize("k", [1, 2, 3])
def test_context_is_the_k_chunks_the_model_was_shown(rag, k):
    result = rag.ask("Where do penguins live?", k=k)

    assert len(result["context"]) == k
    assert rag.llm.seen == ["\n\n".join(result["context"])]


def test_context_chunks_come_verbatim_from_the_pdf(rag, pdf_chunks):
    result = rag.ask("Where do penguins live?", k=3)

    assert all(chunk in pdf_chunks for chunk in result["context"])
    assert MODEL_WRITTEN_CONTEXT not in result["context"]


def test_repeated_searches_are_all_kept_without_duplicates(rag):
    rag.llm.queries = ["penguin feathers", "emperor penguin eggs", "penguin feathers"]

    result = rag.ask("Tell me about penguins", k=1)

    first, second, third = [s["chunks"] for s in result["searches"]]
    assert first != second
    assert first == third
    assert result["context"] == first + second


def test_context_does_not_leak_into_the_next_question(rag):
    rag.ask("Where do penguins live?", k=3)
    rag.llm.queries = []

    assert rag.ask("Hello", k=3)["context"] == []


def test_k_must_be_given(rag):
    with pytest.raises(TypeError):
        rag.ask("Where do penguins live?")


def test_prompt_names_the_real_search_tool(rag):
    from RAG_1.prompts import system_agent_prompt

    tool = rag.make_search_tool(1, [])

    assert f"Use the {tool.name} tool" in system_agent_prompt
