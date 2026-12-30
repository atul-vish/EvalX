"""The penguin test set: all 44 questions, and the 24 harder ones in use."""

from collections import Counter

from conftest import PENGUIN
from test_cli import read_rows

ROWS = read_rows(PENGUIN / "eval_dataset_44.jsonl")


def test_questions_in_use_are_the_harder_ones():
    assert read_rows(PENGUIN / "eval_dataset.jsonl") == ROWS[20:]


def test_first_questions_are_the_ones_in_the_saved_record():
    assert ROWS[:20] == read_rows(PENGUIN / "first_20_questions" / "eval_dataset.jsonl")


def test_harder_questions_come_in_four_types():
    assert Counter(row["type"] for row in ROWS[20:]) == {
        "two_passages": 6, "three_passages": 6, "similar_facts": 6, "not_covered": 6,
    }
    assert len({row["question"] for row in ROWS}) == 44


def test_every_quote_is_in_the_chunk_it_names(rag, pdf_chunks):
    chunks = [" ".join(chunk.split()) for chunk in pdf_chunks]

    for row in ROWS[20:]:
        for passage in row["passages"]:
            assert passage["quote"] in chunks[passage["chunk"] - 1], row["question"]
