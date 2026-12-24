"""Step 2: score the saved answers with DeepEval."""

from .config import METRICS, THRESHOLD, EvalxError
from .storage import complete_rows, count_done, read_rows

CONTEXT_METRICS = ("faithfulness", "contextual_relevancy")


def make_judge(model_name):
    """Return the judge model, or None for DeepEval's default OpenAI judge."""
    if model_name is None:
        return None

    from .gemini import PacedGemini

    return PacedGemini(model=model_name)


def build_metrics(model=None):
    """model=None uses DeepEval's default OpenAI judge."""
    from deepeval.metrics import (
        AnswerRelevancyMetric,
        ContextualRelevancyMetric,
        FaithfulnessMetric,
        GEval,
    )
    from deepeval.test_case import SingleTurnParams

    settings = {"threshold": THRESHOLD, "async_mode": False, "model": model}

    return [
        AnswerRelevancyMetric(**settings),
        FaithfulnessMetric(**settings),
        ContextualRelevancyMetric(**settings),
        GEval(
            name="Correctness",
            criteria=(
                "Determine whether the actual output is factually correct "
                "based on the expected output. Consider factual accuracy, "
                "completeness, and semantic equivalence. Do not penalize "
                "semantically equivalent answers for wording differences."
            ),
            evaluation_params=[
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
            **settings,
        ),
    ]


def should_judge(row):
    """A correct refusal is not an answer, so `evalx check` tests it instead."""
    return row.get("expected_behavior", "answer") == "answer"


def load_answers(version):
    path = version.results_file

    if not path.exists():
        raise EvalxError(
            f"{version.name} has no answers yet. Run: evalx run {version.label}"
        )

    rows = read_rows(path)

    for index, row in enumerate(rows, start=1):
        made_by = (row.get("version"), row.get("retriever_k"))
        if made_by != (version.label, version.retriever_k):
            raise EvalxError(
                f"{path}, row {index}: made by version {made_by[0]} with "
                f"K={made_by[1]}, not by {version.name}."
            )
        # A plain string is the old format, where the model wrote its own context.
        if not isinstance(row.get("context"), list):
            raise EvalxError(f"{path}, row {index}: no list of retrieved chunks.")

    return rows


def load_inputs(version):
    """The answers to score, each marked with the judge that scores it."""
    return [{**row, "judge": version.judge} for row in load_answers(version)]


def count_pending(version):
    rows = load_inputs(version)
    done = count_done(version.evaluated_file, rows)
    return sum(should_judge(row) for row in rows[done:])


def score_answer(row, metrics):
    """Return the row with one score per metric added."""
    if not should_judge(row):
        return {**row, **dict.fromkeys(METRICS)}

    from deepeval import evaluate
    from deepeval.evaluate import AsyncConfig, CacheConfig, ErrorConfig
    from deepeval.test_case import LLMTestCase

    evaluation = evaluate(
        test_cases=[
            LLMTestCase(
                input=row["question"],
                actual_output=row["actual_answer"],
                expected_output=row["expected_answer"],
                retrieval_context=row["context"],
            )
        ],
        metrics=metrics,
        async_config=AsyncConfig(run_async=False),
        error_config=ErrorConfig(ignore_errors=False),
        cache_config=CacheConfig(use_cache=False, write_cache=False),
    )
    [result] = evaluation.test_results

    scores = dict.fromkeys(METRICS)

    for metric in result.metrics_data or []:
        # GEval reports its name as "Correctness [GEval]".
        key = metric.name.lower().split("[")[0].strip().replace(" ", "_")
        if key not in scores:
            raise ValueError(f"Unexpected DeepEval metric: {metric.name}")
        scores[key] = metric.score

    # With nothing retrieved there is no context to judge, and DeepEval
    # would still give a perfect faithfulness score.
    if not row["context"]:
        scores.update(dict.fromkeys(CONTEXT_METRICS))

    return {**row, **scores, "evaluation_success": result.success}


def run(version):
    print(f"\nScoring {version.name} with {version.judge}")

    rows = load_inputs(version)
    metrics = None

    def make_row(row):
        # One set of metrics, so every answer is judged by the same rubric.
        nonlocal metrics
        metrics = metrics or build_metrics(make_judge(version.judge_model))
        return score_answer(row, metrics)

    complete_rows(version.evaluated_file, rows, make_row)
