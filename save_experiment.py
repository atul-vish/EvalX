import json
from statistics import mean
from pathlib import Path

# Configuration
INPUT_FILE = "evaluated_results3.jsonl"
OUTPUT_FILE = "experiment_v3.jsonl"

EXPERIMENT_NAME = "experiment_v3_k2"
RETRIEVER_K = 2
THRESHOLD = 0.7

METRICS = ["answer_relevancy", "faithfulness", "contextual_relevancy", "correctness"]


def safe_mean(results, metric):
    """Calculate average using only valid numeric scores."""

    scores = [
        float(result[metric])
        for result in results
        if isinstance(result.get(metric), (int, float))
        and not isinstance(result.get(metric), bool)
    ]

    return round(mean(scores), 4) if scores else None


def calculate_metric_statistics(results, metric):
    """Calculate metric averages, pass rates, and evaluation counts."""

    scores = [
        float(result[metric])
        for result in results
        if isinstance(result.get(metric), (int, float))
        and not isinstance(result.get(metric), bool)
    ]

    evaluated = len(scores)
    unevaluated = len(results) - evaluated

    passed = sum(score >= THRESHOLD for score in scores)
    failed = evaluated - passed

    return {
        "average_score": round(mean(scores), 4) if scores else None,
        "evaluated": evaluated,
        "passed": passed,
        "failed": failed,
        "unevaluated": unevaluated,
        "pass_rate": round((passed / evaluated) * 100, 2) if evaluated else None,
    }


# Validate input file
input_path = Path(INPUT_FILE)

if not input_path.exists():
    raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")


# Load evaluation results
with open(INPUT_FILE, "r", encoding="utf-8") as file:
    results = [json.loads(line) for line in file if line.strip()]

if not results:
    raise ValueError("No evaluation results found.")


# Calculate statistics for all metrics
metric_results = {
    metric: calculate_metric_statistics(results, metric) for metric in METRICS
}


# Create experiment report
experiment = {
    "experiment": EXPERIMENT_NAME,
    "retriever_k": RETRIEVER_K,
    "number_of_test_cases": len(results),
    "threshold": THRESHOLD,
    "results": metric_results,
}


# Save experiment report
with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    json.dump(experiment, file, indent=4, ensure_ascii=False)


# Display summary
print("\n" + "=" * 55)
print("             EXPERIMENT SAVED SUCCESSFULLY")
print("=" * 55)

print(f"\nExperiment: {EXPERIMENT_NAME}")
print(f"Retriever K: {RETRIEVER_K}")
print(f"Total Test Cases: {len(results)}")
print(f"Threshold: {THRESHOLD}")

for metric, stats in metric_results.items():

    print("\n" + "-" * 45)
    print(metric.replace("_", " ").title())
    print("-" * 45)

    print(f"Average Score: {stats['average_score']}")
    print(f"Evaluated: {stats['evaluated']}/{len(results)}")
    print(f"Passed: {stats['passed']}")
    print(f"Failed: {stats['failed']}")
    print(f"Unevaluated: {stats['unevaluated']}")
    print(f"Pass Rate: {stats['pass_rate']}%")

print("\n" + "=" * 55)
print(f"Experiment saved to: {OUTPUT_FILE}")
print("=" * 55)
