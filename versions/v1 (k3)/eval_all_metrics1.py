import json
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualRelevancyMetric,
    GEval,
)
from deepeval.test_case import LLMTestCase, SingleTurnParams

with open("results1.jsonl", "r", encoding="utf-8") as file:
    results = [json.loads(line) for line in file]

evaluated_results = []

for i, result in enumerate(results, start=1):
    print(f"\nEvaluating test {i}/{len(results)}")

    test_case = LLMTestCase(
        input=result["question"],
        actual_output=result["actual_answer"],
        expected_output=result["expected_answer"],
        retrieval_context=[result["context"]],
    )

    answer_relevency = AnswerRelevancyMetric(threshold=0.7)
    faithfulness = FaithfulnessMetric(threshold=0.7)
    context_relevency = ContextualRelevancyMetric(threshold=0.7)
    correctness = GEval(
        name="Correctness",
        criteria=(
            "Determine whether the actual output is factually correct based on the expected output."
        ),
        evaluation_params=[
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
    )

    answer_relevency.measure(test_case)
    faithfulness.measure(test_case)
    context_relevency.measure(test_case)
    correctness.measure(test_case)

    evaluated_result = {
        **result,
        "answer_relevency": answer_relevency.score,
        "faithfulness": faithfulness.score,
        "conntext_relevency": context_relevency.score,
        "correctness": correctness.score,
    }

    evaluated_results.append(evaluated_result)

    print("Answer Relevency: ", answer_relevency.score)
    print("Faithfulness: ", faithfulness.score)
    print("Conntext Relevency: ", context_relevency.score)
    print("Correctness: ", correctness.score)


with open("evaluated_result1.jsonl", "w", encoding="utf-8") as file:
    for result in evaluated_results:
        file.write(json.dumps(result) + "\n")

print("\nDone! Result save to Evaluated_Results1.jsonl")
