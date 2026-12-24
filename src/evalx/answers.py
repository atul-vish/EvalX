"""Step 1: ask the RAG every question in the dataset."""

import importlib
import sys

from .config import EvalxError
from .storage import complete_rows, count_done, read_rows

# Dataset fields that are passed on to the RAG when a question has them.
RAG_OPTIONS = ("role", "as_of_date")


def make_inputs(project, version):
    if not project.dataset_file.exists():
        raise EvalxError(f"{project.dataset_file} is missing.")

    return [
        {
            "version": version.label,
            "retriever_k": version.retriever_k,
            **row,
        }
        for row in read_rows(project.dataset_file)
    ]


def count_pending(project, version):
    inputs = make_inputs(project, version)
    return len(inputs) - count_done(version.results_file, inputs)


def load_rag(project):
    """Import the RAG's module, which may already index its documents."""
    # The RAG lives in the project folder, not in the installed package.
    if str(project.root) not in sys.path:
        sys.path.insert(0, str(project.root))

    return importlib.import_module(project.rag.split(":")[0])


def rag_options(given):
    return {key: given[key] for key in RAG_OPTIONS if key in given}


def answer_question(given, ask):
    print(f"\nQuestion: {given['question']}")

    result = ask(given["question"], k=given["retriever_k"], **rag_options(given))

    if len(result["searches"]) != 1:
        print(f"Note: the model searched {len(result['searches'])} times")
    print(f"Answer: {result['answer']}")

    return {
        **given,
        "actual_answer": result["answer"],
        "context": result["context"],
        "searches": result["searches"],
        # Recorded only by a RAG that measures them.
        **{key: result[key] for key in ("seconds", "tokens") if result.get(key) is not None},
    }


def run(project, version):
    print(f"\nRunning {version.name}: {version.retriever_k} chunks per search")

    def make_row(given):
        # Loaded only when an answer is missing, because it can cost money.
        ask = getattr(load_rag(project), project.rag.split(":")[1])
        return answer_question(given, ask)

    complete_rows(version.results_file, make_inputs(project, version), make_row)
