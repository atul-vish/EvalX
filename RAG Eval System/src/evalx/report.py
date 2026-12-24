"""Step 3: turn a version's scores into its JSON report."""

import json
from statistics import mean

from .config import METRICS, THRESHOLD, EvalxError
from .score import load_inputs
from .storage import count_done, read_rows


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def metric_statistics(rows, metric):
    scores = [float(row[metric]) for row in rows if is_number(row.get(metric))]
    passed = sum(score >= THRESHOLD for score in scores)

    return {
        "average_score": round(mean(scores), 4) if scores else None,
        "evaluated": len(scores),
        "passed": passed,
        "failed": len(scores) - passed,
        "unevaluated": len(rows) - len(scores),
        "pass_rate": round(passed / len(scores) * 100, 2) if scores else None,
    }


def run(version):
    if not version.evaluated_file.exists():
        raise EvalxError(
            f"{version.name} is not fully scored yet. Run: evalx score {version.label}"
        )

    # Refuses scores that belong to other answers.
    count_done(version.evaluated_file, load_inputs(version))
    rows = read_rows(version.evaluated_file)

    report = {
        "experiment": version.experiment_name,
        "retriever_k": version.retriever_k,
        "number_of_test_cases": len(rows),
        "judge": version.judge,
        "threshold": THRESHOLD,
        "context_source": "retrieved_chunks",
        "results": {metric: metric_statistics(rows, metric) for metric in METRICS},
    }

    path = version.report_file()
    path.write_text(json.dumps(report, indent=4, ensure_ascii=False), "utf-8")
    print(f"\nReport for {version.name} saved to {path}")
