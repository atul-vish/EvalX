"""Step 4: compare the reports and recommend a version.

Selection rule:
  1. Only versions with an average score AND a pass rate for every metric can
     win, so a missing metric cannot help.
  2. mean score     = mean of the metric average scores (0-1)
     mean pass rate = mean of the metric pass rates (0-100)
  3. selection score = SCORE_WEIGHT * mean score
                       + PASS_RATE_WEIGHT * (mean pass rate / 100)
  4. The highest selection score wins. Ties go to the higher mean pass rate,
     then to the smaller retriever K (less context to pay for).

A dataset with eval_labels.jsonl is judged on safety first. A version with a
leak or a wrong policy version, or with answers not yet checked, cannot win.
The rest are ranked on SAFE_METRICS, and a tie goes to the smaller K.
"""

import json
from datetime import datetime, timezone
from statistics import mean

from . import checks as free_checks
from .config import METRICS, EvalxError
from .report import is_number

SCORE_WEIGHT = 0.5
PASS_RATE_WEIGHT = 0.5

SELECTION_METHOD = (
    f"{SCORE_WEIGHT} * mean metric score + "
    f"{PASS_RATE_WEIGHT} * (mean pass rate / 100), all metrics weighted equally; "
    "ties go to the higher mean pass rate, then the smaller retriever K; "
    "experiments missing any metric are excluded"
)

# Contextual relevancy is left out: it rewards reading less, even when that
# misses a needed section.
SAFE_METRICS = ("correctness", "faithfulness", "answer_relevancy", "exact_facts")

SAFE_SELECTION_METHOD = (
    "versions with a leak, a wrong policy version or unchecked answers are removed; "
    f"then {SCORE_WEIGHT} * mean score + {PASS_RATE_WEIGHT} * (mean pass rate / 100) "
    "of correctness, faithfulness, answer relevancy and exact facts; "
    "ties go to the smaller retriever K"
)

EMPTY_STATS = {
    "average_score": None,
    "pass_rate": None,
    "evaluated": 0,
    "passed": 0,
    "failed": 0,
    "unevaluated": 0,
}


def metric_stats(report, metric):
    results = report.get("results", {})
    stats = results.get(metric)

    # Older reports used this name.
    if stats is None and metric == "contextual_relevancy":
        stats = results.get("context_relevancy")

    return {
        key: (stats or {}).get(key, default) for key, default in EMPTY_STATS.items()
    }


def selection_scores(stats_by_metric, name, metrics=METRICS):
    """Return the version's selection scores, or None if a metric is missing."""
    stats = [stats_by_metric[metric][name] for metric in metrics]
    scores = [s["average_score"] for s in stats]
    pass_rates = [s["pass_rate"] for s in stats]

    if not all(map(is_number, scores + pass_rates)):
        return None

    score, pass_rate = mean(scores), mean(pass_rates)

    # Rounding keeps floating point noise from deciding a tie.
    return {
        "mean_metric_score": round(score, 6),
        "mean_pass_rate": round(pass_rate, 4),
        "selection_score": round(
            SCORE_WEIGHT * score + PASS_RATE_WEIGHT * pass_rate / 100, 6
        ),
    }


def disqualification(checks):
    """Why a version with these check results cannot win, or None."""
    if not checks or checks["answers_checked"] < len(checks["rows"]):
        return "not all answers are checked"

    reasons = [
        f"{checks[key]['count']} {what}"
        for key, what in (("leaks", "leak(s)"), ("wrong_version", "wrong policy version(s)"))
        if checks[key]["count"]
    ]
    return ", ".join(reasons) or None


def build_comparison(reports, missing, checks=None):
    """reports maps each version's name to its loaded report.

    checks does the same for the free check results, for a dataset that has them.
    """
    stats = {
        metric: {name: metric_stats(report, metric) for name, report in reports.items()}
        for metric in METRICS
    }
    labels, disqualified = dict(METRICS), {}

    if checks is not None:
        labels["exact_facts"] = "Exact Facts"
        stats["exact_facts"] = {
            name: metric_stats({"results": {"exact_facts": (checks.get(name) or {}).get("exact_facts")}}, "exact_facts")
            for name in reports
        }
        disqualified = {
            name: why for name in reports if (why := disqualification(checks.get(name)))
        }

    ranked = SAFE_METRICS if checks is not None else tuple(METRICS)

    best = {}
    for metric in labels:
        scores = {
            name: s["average_score"]
            for name, s in stats[metric].items()
            if is_number(s["average_score"])
        }
        top = max(scores, key=scores.get) if scores else None
        best[metric] = {"experiment": top, "score": scores[top]} if scores else None

    selection = {
        name: scores
        for name in reports
        if name not in disqualified and (scores := selection_scores(stats, name, ranked))
    }

    def rank(name):
        k = reports[name].get("retriever_k")
        smaller = -k if is_number(k) else float("-inf")
        if checks is not None:
            return (selection[name]["selection_score"], smaller)
        return (
            selection[name]["selection_score"],
            selection[name]["mean_pass_rate"],
            smaller,
        )

    recommendation = None
    if selection:
        winner = max(selection, key=rank)
        recommendation = {
            "experiment": winner,
            "retriever_k": reports[winner].get("retriever_k"),
            **selection[winner],
            "selection_method": SELECTION_METHOD if checks is None else SAFE_SELECTION_METHOD,
            "note": (
                "This is a descriptive aggregate, not a statistically "
                "validated universal optimum."
            ),
        }

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "experiments": {
            name: {
                "experiment_id": report.get("experiment_id"),
                "retriever_k": report.get("retriever_k"),
                "test_cases": report.get("number_of_test_cases"),
                # None when the report does not say, as in versions/.
                "judge": report.get("judge"),
            }
            for name, report in reports.items()
        },
        "metrics": {
            metric: {"label": label, "experiments": stats[metric]}
            for metric, label in labels.items()
        },
        "disqualified": disqualified,
        "best_experiments": best,
        "overall_recommendation": recommendation,
        "selection_scores": selection,
        "missing_reports": missing,
    }


def print_comparison(comparison):
    names = list(comparison["experiments"])
    width = max(18, *(len(name) + 2 for name in names))

    def print_row(label, values):
        print(f"{label:25}" + "".join(f"{value:>{width}}" for value in values))

    def show(value, suffix="", digits=4):
        return f"{value:.{digits}f}{suffix}" if is_number(value) else "N/A"

    for title, key, suffix, digits in (
        ("AVERAGE SCORES", "average_score", "", 4),
        # pass_rate is already a percentage (0-100) in the reports.
        ("PASS RATES", "pass_rate", "%", 2),
    ):
        print()
        print_row(title, names)
        for metric in comparison["metrics"].values():
            values = [metric["experiments"][name][key] for name in names]
            print_row(metric["label"], [show(v, suffix, digits) for v in values])

    print()
    chosen = [comparison["selection_scores"].get(name, {}) for name in names]
    print_row("SELECTION SCORE", [show(s.get("selection_score")) for s in chosen])

    for name in comparison["missing_reports"]:
        print(f"\nNot compared: {name} has no report yet.")

    for name, why in comparison["disqualified"].items():
        print(f"\n{name} cannot win: {why}.")

    best = comparison["overall_recommendation"]
    if best:
        print(f"\nRecommended: {best['experiment']}")
        print(f"Rule: {best['selection_method']}")
    elif comparison["disqualified"]:
        print("\nNo recommendation: no version is both safe and fully scored.")
    else:
        print("\nNo version has a score and a pass rate for every metric.")


def run(project, versions, old=False):
    if old:
        reports_dir = project.old_reports_dir
        output_file = project.root / "experiment_comparison_final.json"
    else:
        reports_dir = project.reruns_dir
        output_file = reports_dir / "experiment_comparison.json"

    reports, missing = {}, []

    for version in versions:
        path = version.report_file(reports_dir)
        if path.exists():
            reports[version.name] = json.loads(path.read_text("utf-8"))
        else:
            missing.append(version.name)

    if len(reports) < 2:
        raise EvalxError(
            f"Comparing needs at least two reports in {reports_dir}, and "
            f"{len(reports)} of the chosen versions has one. "
            "Run: evalx all"
        )

    sizes = {name: r.get("number_of_test_cases") for name, r in reports.items()}
    if len(set(sizes.values())) > 1:
        raise EvalxError(
            "These reports used different test sets, so they cannot be compared: "
            + ", ".join(f"{name} has {size} questions" for name, size in sizes.items())
        )

    judges = {name: r.get("judge") for name, r in reports.items()}
    if len(set(judges.values())) > 1:
        raise EvalxError(
            "These reports used different judge models, so they cannot be compared: "
            + ", ".join(f"{name} used {judge}" for name, judge in judges.items())
        )

    checked = None
    if project.labels_file.exists() and not old:
        checked = {
            v.name: free_checks.evaluate(project, v) for v in versions if v.name in reports
        }

    comparison = build_comparison(reports, missing, checked)
    print_comparison(comparison)

    if old:
        print("\nWARNING: these old reports did not score the retrieved text,")
        print("so do not rely on their winner.")

    output_file.write_text(
        json.dumps(comparison, indent=4, ensure_ascii=False), "utf-8"
    )
    print(f"\nComparison saved to {output_file}")
