import json
import os

from deepeval import evaluate
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualRelevancyMetric,
    GEval,
)
from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.evaluate import CacheConfig, AsyncConfig, ErrorConfig

# ==========================================
# 1. CONFIGURATION
# ==========================================

INPUT_FILE = "results3.jsonl"
OUTPUT_FILE = "evaluated_results3.jsonl"

THRESHOLD = 0.7


# ==========================================
# 2. LOAD DATASET
# ==========================================

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(f"Dataset not found: {INPUT_FILE}")

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    results = [json.loads(line) for line in file if line.strip()]

if not results:
    raise ValueError("Dataset is empty. No test cases available.")

print(f"\nLoaded {len(results)} test cases.")


# ==========================================
# 3. CREATE TEST CASES
# ==========================================

questions_tests = []

for i, result in enumerate(results, start=1):

    context = result["context"]

    # Normalize retrieval context
    if isinstance(context, str):
        retrieval_context = [context]

    elif isinstance(context, list):
        retrieval_context = context

    else:
        raise ValueError(f"Invalid context format in test case {i}")

    test_case = LLMTestCase(
        input=result["question"],
        actual_output=result["actual_answer"],
        expected_output=result["expected_answer"],
        retrieval_context=retrieval_context,
    )

    questions_tests.append(test_case)


print(f"Prepared {len(questions_tests)} test cases.")

# ==========================================
# 4. INITIALIZE METRICS
# ==========================================

answer_relevancy = AnswerRelevancyMetric(
    threshold=THRESHOLD,
    async_mode=False,
)

faithfulness = FaithfulnessMetric(
    threshold=THRESHOLD,
    async_mode=False,
)

contextual_relevancy = ContextualRelevancyMetric(
    threshold=THRESHOLD,
    async_mode=False,
)

correctness = GEval(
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
    threshold=THRESHOLD,
    async_mode=False,
)


metrics = [
    answer_relevancy,
    faithfulness,
    contextual_relevancy,
    correctness,
]


# ==========================================
# 5. RUN EVALUATION
# ==========================================

print("\nStarting DeepEval evaluation...\n")

evaluation_run = evaluate(
    test_cases=questions_tests,
    metrics=metrics,
    async_config=AsyncConfig(
        run_async=False,
    ),
    error_config=ErrorConfig(
        ignore_errors=False,
    ),
    cache_config=CacheConfig(
        use_cache=False,
        write_cache=False,
    ),
)


# ==========================================
# 6. EXTRACT EVALUATION RESULTS
# ==========================================

evaluated_results = []

metric_totals = {
    "answer_relevancy": 0,
    "faithfulness": 0,
    "contextual_relevancy": 0,
    "correctness": 0,
}

metric_passes = {
    "answer_relevancy": 0,
    "faithfulness": 0,
    "contextual_relevancy": 0,
    "correctness": 0,
}

metric_counts = {
    "answer_relevancy": 0,
    "faithfulness": 0,
    "contextual_relevancy": 0,
    "correctness": 0,
}


for i, (original_result, test_result) in enumerate(
    zip(results, evaluation_run.test_results),
    start=1,
):

    scores = {
        "answer_relevancy": None,
        "faithfulness": None,
        "contextual_relevancy": None,
        "correctness": None,
    }

    print(f"\nTest Case {i}")
    print("-" * 45)

    for metric in test_result.metrics_data or []:

        metric_name = metric.name.strip().lower()

        score = metric.score

        if metric_name == "answer relevancy":
            key = "answer_relevancy"

        elif metric_name == "faithfulness":
            key = "faithfulness"

        elif metric_name == "contextual relevancy":
            key = "contextual_relevancy"

        elif metric_name.startswith("correctness"):
            key = "correctness"

        else:
            continue

        scores[key] = score

        if score is not None:
            metric_totals[key] += score
            metric_counts[key] += 1

            if metric.success:
                metric_passes[key] += 1

        print(
            f"{metric.name}: {score} | "
            f"Status: {'PASS' if metric.success else 'FAIL'}"
        )

    # Preserve original dataset fields
    evaluated_result = {
        **original_result,
        **scores,
    }

    # Preserve evaluation status
    evaluated_result["evaluation_success"] = test_result.success

    evaluated_results.append(evaluated_result)


# ==========================================
# 7. SAVE EVALUATED RESULTS
# ==========================================

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

    for result in evaluated_results:

        file.write(json.dumps(result, ensure_ascii=False) + "\n")


# ==========================================
# 8. GENERATE EVALUATION SUMMARY
# ==========================================

print("\n" + "=" * 55)
print("                 EVALUATION REPORT")
print("=" * 55)

print(f"\nTotal test cases: {len(results)}")
print(f"Processed test cases: {len(evaluated_results)}")

print("\nMETRIC-WISE PERFORMANCE")
print("-" * 55)

for metric_name in metric_totals:

    count = metric_counts[metric_name]

    if count == 0:
        print(f"{metric_name}: No valid scores")
        continue

    average = metric_totals[metric_name] / count

    pass_rate = (metric_passes[metric_name] / count) * 100

    print(f"\nMetric: {metric_name}")
    print(f"Average Score: {average:.4f}")
    print(f"Passed: {metric_passes[metric_name]}/{count}")
    print(f"Pass Rate: {pass_rate:.2f}%")


print("\n" + "=" * 55)

print("EVALUATION COMPLETED!")

print("=" * 55)

print(f"Total test cases: {len(results)}")
print(f"Saved results: {OUTPUT_FILE}")

print("=" * 55)
