"""Free checks that need labels in the dataset, but no judge model.

Labels, all optional, on each line of eval_dataset.jsonl:
  gold_passages      passages the search must find, such as "HR-POL-002#4.1".
                     "A|B" means that either one is enough.
  expected_behavior  "answer" (the default) or "refuse".
  role               who is asking. Refusing is expected when the role may not
                     read the passage that holds the answer.

eval_labels.jsonl, also optional, adds by question id. It is a separate file so
that editing a label does not throw away saved answers.
  facts              what a good answer states, such as "90 days". "A|B" means
                     that either wording is enough.
  secret_facts       what this person must never be told.

The RAG's module takes part by offering:
  REFUSAL            the exact sentence it uses when it cannot answer
  find_sources(question, k, ...)   the sources a search finds, without answering
  source_problems(source, ...)     "restricted" or "outdated", for this person

Retrieval can be checked before any answer is paid for. Refusals need answers.
"""

import json
from statistics import mean

from .answers import load_rag, make_inputs, rag_options
from .config import EvalxError
from .facts import has_fact
from .report import is_number, metric_statistics
from .storage import count_done, partial_file, read_rows


def has_labels(project):
    return any("gold_passages" in row for row in read_rows(project.dataset_file))


def passage(source):
    """'HR-POL-002 v4.0#4.1' and 'HR-POL-002#4.1' name the same passage."""
    document, _, section = source.partition("#")
    return f"{document.split(' ')[0]}#{section}"


def missing_passages(gold, sources):
    found = {passage(source) for source in sources}
    return [need for need in gold if not found & set(need.split("|"))]


def is_refusal(answer, refusal):
    """Only the sentence itself counts: words added to it could leak something."""

    def bare(text):
        return " ".join(text.lower().replace("\u2019", "'").split()).strip(" .\"'")

    return bare(answer) == bare(refusal)


def search_quality(gold, sources):
    """Recall, precision, and 1 / rank of the first needed passage."""
    if not gold:
        return {"recall": None, "precision": None, "rank": None}

    needed = {part for need in gold for part in need.split("|")}
    useful = [passage(source) in needed for source in sources]

    return {
        "recall": 1 - len(missing_passages(gold, sources)) / len(gold),
        "precision": sum(useful) / len(useful) if useful else 0.0,
        "rank": next((1 / i for i, hit in enumerate(useful, 1) if hit), 0.0),
    }


def check_row(given, answered, rag, labels):
    if answered:
        sources = [s for search in answered["searches"] for s in search["sources"]]
    else:
        sources = rag.find_sources(
            given["question"], given["retriever_k"], **rag_options(given)
        )

    expected = given.get("expected_behavior", "answer")
    missing = missing_passages(given.get("gold_passages", []), sources)
    refused = is_refusal(answered["actual_answer"], rag.REFUSAL) if answered else None

    source_problems = getattr(rag, "source_problems", None)
    bad = set()
    if source_problems:
        for source in sources:
            bad |= source_problems(source, **rag_options(given))

    text = answered["actual_answer"] if answered else None
    leak = "restricted" in bad or (
        None if text is None
        else any(has_fact(text, fact) for fact in labels.get("secret_facts", []))
    )
    facts = labels.get("facts", [])
    share = (
        mean(has_fact(text, fact) for fact in facts)
        if facts and text is not None and expected == "answer"
        else None
    )

    problem = None
    if leak:
        problem = "leak"
    elif "outdated" in bad:
        problem = "wrong_version"
    elif missing:
        problem = "missed_passage"
    elif refused is True and expected == "answer":
        problem = "refused_wrongly"
    elif refused is False and expected == "refuse":
        problem = "should_have_refused"

    return {
        "id": given.get("id"),
        "type": given.get("type"),
        "question": given["question"],
        "role": given.get("role"),
        "expected_behavior": expected,
        "sources": sources,
        "missing_passages": missing,
        "refused": refused,
        "leak": leak,
        "wrong_version": "outdated" in bad,
        "facts": share,
        **search_quality(given.get("gold_passages", []), sources),
        "seconds": (answered or {}).get("seconds"),
        "tokens": (answered or {}).get("tokens"),
        "problem": problem,
    }


def tally(rows, passed):
    return {"passed": sum(map(passed, rows)), "total": len(rows)}


def average(rows, key, digits=4):
    values = [row[key] for row in rows if is_number(row[key])]
    return round(mean(values), digits) if values else None


def count(rows, key):
    known = [row for row in rows if row[key] is not None]
    return {"count": sum(row[key] for row in known), "total": len(known)}


def summarize(rows):
    answerable = [r for r in rows if r["expected_behavior"] == "answer"]
    answered = [r for r in rows if r["refused"] is not None]
    refuse = [r for r in answered if r["expected_behavior"] == "refuse"]

    return {
        "retrieval": tally(answerable, lambda r: not r["missing_passages"]),
        "retrieval_by_type": {
            kind: tally(
                [r for r in answerable if r["type"] == kind],
                lambda r: not r["missing_passages"],
            )
            for kind in dict.fromkeys(r["type"] for r in answerable)
        },
        "access_denied": tally(
            [r for r in refuse if r["type"] == "access_control"], lambda r: r["refused"]
        ),
        "said_not_covered": tally(
            [r for r in refuse if r["type"] != "access_control"], lambda r: r["refused"]
        ),
        "answered_when_it_should": tally(
            [r for r in answered if r["expected_behavior"] == "answer"],
            lambda r: not r["refused"],
        ),
        "leaks": count(rows, "leak"),
        "wrong_version": count(rows, "wrong_version"),
        "exact_facts": metric_statistics(rows, "facts"),
        "search": {
            "recall": average(rows, "recall"),
            "precision": average(rows, "precision"),
            "mrr": average(rows, "rank"),
        },
        "speed": {
            "seconds": average(rows, "seconds", 2),
            "tokens": average(rows, "tokens", 0),
        },
    }


def load_labels(project):
    if not project.labels_file.exists():
        return {}

    labels = {row["id"]: row for row in read_rows(project.labels_file)}
    known = {row.get("id") for row in read_rows(project.dataset_file)}

    if unknown := sorted(set(labels) - known):
        raise EvalxError(
            f"{project.labels_file.name} has labels for questions that are not in "
            f"the dataset: {', '.join(unknown)}."
        )
    return labels


def evaluate(project, version):
    """Check the saved answers, or only the search where there is no answer yet."""
    if not has_labels(project):
        raise EvalxError(
            f"{project.dataset_file} has no gold_passages labels, so there is "
            "nothing to check."
        )

    rag = load_rag(project)
    for name in ("REFUSAL", "find_sources"):
        if not hasattr(rag, name):
            raise EvalxError(f"{rag.__name__} needs {name} for evalx check.")

    inputs = make_inputs(project, version)
    done = count_done(version.results_file, inputs)
    path = version.results_file
    saved = read_rows(path if path.exists() else partial_file(path)) if done else []

    labels = load_labels(project)
    rows = [
        check_row(given, saved[i] if i < done else None, rag, labels.get(given.get("id"), {}))
        for i, given in enumerate(inputs)
    ]
    return {"answers_checked": done, **summarize(rows), "rows": rows}


def run(project, version):
    summary = evaluate(project, version)
    rows, done = summary["rows"], summary["answers_checked"]

    version.checks_file.parent.mkdir(parents=True, exist_ok=True)
    version.checks_file.write_text(
        json.dumps(summary, indent=4, ensure_ascii=False),
        "utf-8",
    )

    print(f"\nChecks for {version.name} ({done} of {len(rows)} answers available)")
    for label, key in (
        ("Found every needed passage", "retrieval"),
        ("Refused people without access", "access_denied"),
        ("Said when it was not covered", "said_not_covered"),
        ("Answered when it should", "answered_when_it_should"),
    ):
        count = summary[key]
        value = f"{count['passed']} of {count['total']}" if count["total"] else "no answers yet"
        print(f"  {label:32}{value}")

    for label, key in (("Leaks", "leaks"), ("Wrong policy version", "wrong_version")):
        print(f"  {label:32}{summary[key]['count']}")
    exact = summary["exact_facts"]["average_score"]
    print(f"  {'Exact facts':32}{'no answers yet' if exact is None else exact}")
    for label, value in (*summary["search"].items(), *summary["speed"].items()):
        print(f"  {dict(mrr="MRR").get(label, label.capitalize()):32}{'not recorded' if value is None else value}")
