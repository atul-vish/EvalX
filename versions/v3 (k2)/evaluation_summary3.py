import json
from statistics import mean

INPUT_FILE = "evaluated_results3.jsonl"

METRICS = ["answer_relevancy", "faithfulness", "contextual_relevancy", "correctness"]

THRESHOLD = 0.7


# Load evaluation results
with open(INPUT_FILE, "r", encoding="utf-8") as file:
    results = [json.loads(line) for line in file if line.strip()]

if not results:
    raise ValueError("No evaluation results found.")

print("\n" + "=" * 55)
print("                 RAG EVALUATION SUMMARY")
print("=" * 55)

print(f"\nTotal Test Cases: {len(results)}")
print(f"Pass Threshold: {THRESHOLD}")

for metric in METRICS:

    # Collect only valid numeric scores
    valid_scores = []

    # Track records where evaluation failed or was skipped
    missing_records = []

    for index, result in enumerate(results, start=1):

        score = result.get(metric)

        if isinstance(score, (int, float)) and not isinstance(score, bool):
            valid_scores.append(float(score))
        else:
            missing_records.append(index)

    print("\n" + "-" * 55)
    print(metric.replace("_", " ").title())
    print("-" * 55)

    evaluated = len(valid_scores)
    unevaluated = len(missing_records)

    if evaluated == 0:
        print("Average Score: N/A")
        print("Passed: 0")
        print("Failed: 0")
        print(f"Unevaluated: {unevaluated}")
        print("Pass Rate: N/A")
        continue

    average_score = mean(valid_scores)

    passed = sum(score >= THRESHOLD for score in valid_scores)
    failed = evaluated - passed

    pass_rate = (passed / evaluated) * 100

    print(f"Average Score: {average_score:.3f}")
    print(f"Evaluated: {evaluated}/{len(results)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Unevaluated: {unevaluated}")
    print(f"Pass Rate: {pass_rate:.1f}%")

    if missing_records:
        print(f"Missing Score Records: {missing_records}")

print("\n" + "=" * 55)
print("                 EVALUATION COMPLETED")
print("=" * 55)
