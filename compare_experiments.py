import json
from pathlib import Path
from datetime import datetime, timezone

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

EXPERIMENT_FILES = {
    "v1 (k3)": BASE_DIR / "versions" / "v1 (k3)" / "experiment_v1.jsonl",
    "v2 (k1)": BASE_DIR / "versions" / "v2 (k1)" / "experiment_v2.jsonl",
    "v3 (k2)": BASE_DIR / "versions" / "v3 (k2)" / "experiment_v3.jsonl",
}

OUTPUT_FILE = BASE_DIR / "experiment_comparison_final.json"

METRICS = {
    "answer_relevancy": "Answer Relevancy",
    "faithfulness": "Faithfulness",
    "contextual_relevancy": "Contextual Relevancy",
    "correctness": "Correctness",
}


# ==========================================
# 2. LOAD EXPERIMENTS
# ==========================================


def load_experiment(path):

    if not path.exists():
        raise FileNotFoundError(f"Experiment file not found: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


experiments = {name: load_experiment(path) for name, path in EXPERIMENT_FILES.items()}


# ==========================================
# 3. EXTRACT METRIC STATISTICS
# ==========================================


def get_metric_stats(experiment, metric):

    results = experiment.get("results", {})

    stats = results.get(metric)

    # Backward compatibility with older experiment files
    if stats is None and metric == "contextual_relevancy":
        stats = results.get("context_relevancy")

    if not stats:
        return {
            "average_score": None,
            "pass_rate": None,
            "evaluated": 0,
            "passed": 0,
            "failed": 0,
            "unevaluated": 0,
        }

    return {
        "average_score": stats.get("average_score"),
        "pass_rate": stats.get("pass_rate"),
        "evaluated": stats.get("evaluated", 0),
        "passed": stats.get("passed", 0),
        "failed": stats.get("failed", 0),
        "unevaluated": stats.get("unevaluated", 0),
    }


# ==========================================
# 4. PREPARE COMPARISON DATA
# ==========================================

comparison = {
    "generated_at": datetime.now(timezone.utc).isoformat(),
    "experiments": {},
    "metrics": {},
    "best_experiments": {},
    "overall_recommendation": {},
}

for name, experiment in experiments.items():

    comparison["experiments"][name] = {
        "experiment_id": experiment.get("experiment_id"),
        "retriever_k": experiment.get("retriever_k"),
        "test_cases": experiment.get("number_of_test_cases"),
    }


for metric_key, metric_label in METRICS.items():

    metric_data = {}

    for name, experiment in experiments.items():

        metric_data[name] = get_metric_stats(experiment, metric_key)

    comparison["metrics"][metric_key] = {
        "label": metric_label,
        "experiments": metric_data,
    }

    valid_scores = {
        name: stats["average_score"]
        for name, stats in metric_data.items()
        if isinstance(stats["average_score"], (int, float))
    }

    if valid_scores:

        best_name = max(valid_scores, key=valid_scores.get)

        comparison["best_experiments"][metric_key] = {
            "experiment": best_name,
            "score": valid_scores[best_name],
        }

    else:
        comparison["best_experiments"][metric_key] = None


# ==========================================
# 5. DETERMINE OVERALL RECOMMENDATION
# ==========================================

# Select the experiment with the highest mean of the
# available four metric averages. All metrics have equal weight.

overall_scores = {}

for name in experiments:

    scores = [
        comparison["metrics"][metric]["experiments"][name]["average_score"]
        for metric in METRICS
    ]

    valid_scores = [score for score in scores if isinstance(score, (int, float))]

    if valid_scores:
        overall_scores[name] = sum(valid_scores) / len(valid_scores)


if overall_scores:

    recommended = max(overall_scores, key=overall_scores.get)

    comparison["overall_recommendation"] = {
        "experiment": recommended,
        "retriever_k": comparison["experiments"][recommended]["retriever_k"],
        "mean_metric_score": overall_scores[recommended],
        "selection_method": "Unweighted mean of available metric averages",
        "note": (
            "This is a descriptive aggregate, not a statistically "
            "validated universal optimum."
        ),
    }

else:

    comparison["overall_recommendation"] = None


# ==========================================
# 6. DISPLAY TERMINAL REPORT
# ==========================================

WIDTH = 85

print("\n" + "=" * WIDTH)
print("                         EXPERIMENT COMPARISON")
print("=" * WIDTH)

for name, data in comparison["experiments"].items():

    print(f"\n{name}")
    print(f"Experiment ID: {data['experiment_id']}")
    print(f"Retriever K: {data['retriever_k']}")
    print(f"Test Cases: {data['test_cases']}")


print("\n" + "=" * WIDTH)
print("                         METRIC COMPARISON")
print("=" * WIDTH)

names = list(experiments.keys())

print("\nAVERAGE SCORES\n")

print(f"{'Metric':25}", end="")

for name in names:
    print(f"{name:20}", end="")

print("\n" + "-" * WIDTH)

for metric_key, metric_label in METRICS.items():

    print(f"{metric_label:25}", end="")

    for name in names:

        score = comparison["metrics"][metric_key]["experiments"][name]["average_score"]

        value = f"{score:.4f}" if score is not None else "N/A"

        print(f"{value:20}", end="")

    print()


print("\nPASS RATES (%)\n")

print(f"{'Metric':25}", end="")

for name in names:
    print(f"{name:20}", end="")

print("\n" + "-" * WIDTH)

for metric_key, metric_label in METRICS.items():

    print(f"{metric_label:25}", end="")

    for name in names:

        rate = comparison["metrics"][metric_key]["experiments"][name]["pass_rate"]

        value = f"{rate * 100:.2f}%" if rate is not None else "N/A"

        print(f"{value:20}", end="")

    print()


print("\n" + "=" * WIDTH)
print("                         BEST EXPERIMENT")
print("=" * WIDTH)

for metric_key, metric_label in METRICS.items():

    best = comparison["best_experiments"][metric_key]

    if best:

        print(f"{metric_label}: {best['experiment']} " f"({best['score']:.4f})")

    else:

        print(f"{metric_label}: No valid scores")


print("\n" + "=" * WIDTH)
print("                    OVERALL RECOMMENDATION")
print("=" * WIDTH)

recommendation = comparison["overall_recommendation"]

if recommendation:

    print(f"Experiment: {recommendation['experiment']}")
    print(f"Retriever K: {recommendation['retriever_k']}")
    print(f"Mean Metric Score: {recommendation['mean_metric_score']:.4f}")

else:

    print("No experiment has valid metric scores.")


# ==========================================
# 7. SAVE COMPARISON TO JSON
# ==========================================

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

    json.dump(comparison, file, indent=4, ensure_ascii=False)


print("\n" + "=" * WIDTH)
print("                    COMPARISON COMPLETED")
print("=" * WIDTH)

print(f"\nJSON report saved successfully:")
print(OUTPUT_FILE)

print("=" * WIDTH)
