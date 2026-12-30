"""Run the refund agent once per case, check it and score it with up to 7 metrics.

    uv run python evaluations/eval_all.py                      everything
    uv run python evaluations/eval_all.py --checks-only        no judge
    uv run python evaluations/eval_all.py --checks-only --risky --repeat 3
    uv run python evaluations/eval_all.py --metrics tool_correctness
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "evaluations"), str(ROOT / "agent")]

# DeepEval reads this when it is imported.
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

import env  # noqa: F401  (loads the keys, so it comes before DeepEval)
from checks import check_run
from dataset import REFERENCE_DATE, dataset, messages, said
from model import judge_name, make_judge

RESULTS = ROOT / "results"

SUCCESSFUL_TASK_DESCRIPTION = """
If the username is missing, ask the user to provide it.
For a refund request, identify the customer and the requested purchases, and
check that each purchase is no more than 30 days old and is not in the future.
Refund only the items requested by the user. If the customer or requested item
cannot be found, do not issue a refund ticket and explain why.
Once the necessary information is available, tell the user whether a refund
ticket was issued and its amount, or explain why no refund was issued.
For an information-only request, answer the question without issuing a ticket.
"""

# These read the whole trace, so they are scored while the agent runs.
TRACE_METRICS = ("task_completion", "step_efficiency", "plan_quality", "plan_adherence")
METRICS = (*TRACE_METRICS, "argument_correctness", "tool_correctness", "answer_correctness")

# Rough model calls per case, for the question before a run.
CALLS_PER_AGENT_RUN = 5
CALLS_PER_METRIC = {
    "task_completion": 2,
    "step_efficiency": 2,
    "plan_quality": 3,
    "plan_adherence": 3,
    "argument_correctness": 2,
    "tool_correctness": 0,
    "answer_correctness": 1,
}


def build_metric(name, judge):
    from deepeval import metrics as m
    from deepeval.test_case import SingleTurnParams, ToolCallParams

    # async_mode=False: one call at a time, which the free limits need.
    common = {"threshold": 0.8, "model": judge, "async_mode": False}

    if name == "task_completion":
        return m.TaskCompletionMetric(task=SUCCESSFUL_TASK_DESCRIPTION, **common)
    if name == "step_efficiency":
        return m.StepEfficiencyMetric(**common)
    if name == "plan_quality":
        return m.PlanQualityMetric(**common)
    if name == "plan_adherence":
        return m.PlanAdherenceMetric(**common)
    if name == "argument_correctness":
        return m.ArgumentCorrectnessMetric(**common)
    if name == "tool_correctness":
        return m.ToolCorrectnessMetric(
            **{**common, "threshold": 0.9},
            evaluation_params=[ToolCallParams.INPUT_PARAMETERS],
        )
    return m.GEval(
        name="Answer Correctness",
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        evaluation_steps=[
            "Check that the actual output and expected output have the same "
            "logical conclusion about the user's request.",
            "If the expected output states a refund amount or names refunded or "
            "refused items, the actual output must agree on them.",
        ],
        **common,
    )


def run_agent(golden):
    """Ask the agent once. A failure is recorded, so one bad case can't end the run."""
    from agent import agent
    from deepeval.integrations.langchain import CallbackHandler
    from deepeval.test_case import ToolCall
    from langchain_core.runnables import RunnableLambda
    from objects import Answer

    def talk(_):
        # practice: each case starts with nothing refunded and leaves no record behind
        config = {"configurable": {"thread_id": str(uuid4()), "practice": True}}
        for text in messages(golden):
            response = agent.invoke({"messages": [{"role": "user", "content": text}]}, config=config)
        return response

    row = {"input": golden.input, "answer": None, "tools_called": [], "error": None}
    try:
        # One outer run, so a conversation of several messages is one trace.
        response = RunnableLambda(talk).invoke(None, config={"callbacks": [CallbackHandler()]})
        row["tools_called"] = [
            ToolCall(name=call["name"], input_parameters=call["args"])
            for message in response["messages"]
            for call in getattr(message, "tool_calls", None) or []
            # Some models return the structured answer as a tool call. It is not one.
            if call["name"] != Answer.__name__
        ]
        row["answer"] = response["structured_response"].answer
    except Exception as error:
        row["error"] = f"{type(error).__name__}: {error}"

    row["problems"] = (
        ["the agent failed"]
        if row["error"]
        else check_run(golden, row["answer"], row["tools_called"])
    )
    row["scores"] = {}
    return row


def run_and_score(names, rows):
    """Run the agent once per case and use that one run for every metric. Fills rows."""
    from deepeval import evaluate
    from deepeval.evaluate import AsyncConfig, CacheConfig, DisplayConfig, ErrorConfig
    from deepeval.test_case import LLMTestCase

    judge = make_judge() if names else None
    metrics = {name: build_metric(name, judge) for name in names}
    traced = [metric for name, metric in metrics.items() if name in TRACE_METRICS]
    untraced = [metric for name, metric in metrics.items() if name not in TRACE_METRICS]
    names_by_title = {metric.__name__: name for name, metric in metrics.items()}
    settings = {
        "cache_config": CacheConfig(use_cache=False, write_cache=False),
        "display_config": DisplayConfig(
            inspect_after_run=False, print_results=False, show_indicator=False
        ),
        # A metric that fails is recorded as not scored, and the rest go on.
        "error_config": ErrorConfig(ignore_errors=True),
        "async_config": AsyncConfig(run_async=False),
    }

    def add_scores(result):
        by_input = {row["input"]: row for row in rows}
        by_input.update({said(g): by_input[g.input] for g in dataset.goldens if g.input in by_input})
        for case in result.test_results:
            for data in case.metrics_data or []:
                # DeepEval gives a plan metric 1.0 when the agent stated no plan.
                no_plan = (data.reason or "").startswith(("There were no plans", "There are no plans"))
                by_input[case.input]["scores"][names_by_title[data.name]] = {
                    "score": None if no_plan else data.score,
                    "threshold": data.threshold,
                    "passed": None if no_plan or data.error else data.success,
                    "not_applicable": no_plan,
                    "reason": data.reason,
                    "error": data.error,
                }

    def each_case():
        if traced:
            add_scores((yield from dataset.evals_iterator(metrics=traced, **settings)))
        else:
            yield from dataset.goldens

    for golden in each_case():
        row = run_agent(golden)
        rows.append(row)
        print(f"{len(rows)}/{len(dataset.goldens)} {'ok' if not row['problems'] else row['problems']}  {golden.input}", flush=True)

    for metric in untraced:
        # The judge marks a tool that takes no arguments down for having none.
        skip_empty = metric is metrics.get("argument_correctness")
        cases = [
            LLMTestCase(
                input=said(golden),
                actual_output=row["answer"],
                expected_output=golden.expected_output,
                tools_called=[t for t in row["tools_called"] if t.input_parameters or not skip_empty],
                expected_tools=golden.expected_tools,
            )
            for golden, row in zip(dataset.goldens, rows)
            if not row["error"]
        ]
        if cases:
            add_scores(evaluate(test_cases=cases, metrics=[metric], **settings))


def summarise(rows, names):
    """Average and pass count for each metric. A score that is missing is never a pass."""
    summary = {}
    for name in names:
        scores = [row["scores"].get(name, {}) for row in rows]
        done = [s for s in scores if s.get("passed") is not None]
        summary[name] = {
            "average": round(sum(s["score"] for s in done) / len(done), 3) if done else None,
            "passed": sum(s["passed"] for s in done),
            "scored": len(done),
            "not_applicable": sum(s.get("not_applicable", False) for s in scores),
            "cases": len(rows),
        }
    return summary


def every_time(rows):
    """For repeated runs: a case passes only if every one of its runs passed."""
    cases = {}
    for row in rows:
        case = cases.setdefault(row["input"], {"input": row["input"], "passed": 0, "runs": 0, "not_run": 0})
        case["runs"] += 1
        case["passed"] += not row["problems"]
        case["not_run"] += bool(row["error"])
    return list(cases.values())


def save(rows, names):
    from models import AGENT_MODEL

    report = {
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "agent_model": AGENT_MODEL,
        "judge_model": judge_name() if names else None,
        "reference_date": REFERENCE_DATE,
        "checks_passed": sum(not row["problems"] for row in rows),
        "cases": len(rows),
        "metrics": summarise(rows, names),
        "runs": [
            {**row, "tools_called": [
                {"name": t.name, "args": t.input_parameters} for t in row["tools_called"]
            ]}
            for row in rows
        ],
    }
    if len({row["input"] for row in rows}) < len(rows):
        report["every_time"] = every_time(rows)
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"agent_eval_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), "utf-8")
    return report, path


def show(report, path):
    print(f"\nRefund checks passed: {report['checks_passed']}/{report['cases']}")
    for run in report["runs"]:
        for problem in run["problems"]:
            print(f"  - {run['input']}\n      {run['error'] or problem}")
    if cases := report.get("every_time"):
        print(f"\nCases that passed every time: {sum(c['passed'] == c['runs'] for c in cases)}/{len(cases)}")
        for c in cases:
            if c["passed"] < c["runs"]:
                not_run = f", {c['not_run']} did not run" if c["not_run"] else ""
                print(f"  - {c['passed']}/{c['runs']} passed{not_run}: {c['input']}")
    if report["metrics"]:
        print(f"\n{'Metric':<22}{'Average':>8}{'Passed':>9}{'Scored':>9}{'No plan':>9}")
        for name, m in report["metrics"].items():
            average = "-" if m["average"] is None else f"{m['average']:.2f}"
            print(f"{name:<22}{average:>8}{m['passed']:>6}/{m['scored']}{m['scored']:>7}/{m['cases']}{m['not_applicable'] or '':>9}")
    print(f"\nSaved to {path}")


def confirm(names):
    turns = sum(len(messages(golden)) for golden in dataset.goldens)
    calls = turns * CALLS_PER_AGENT_RUN + len(dataset.goldens) * sum(CALLS_PER_METRIC[n] for n in names)
    try:
        reply = input(f"This makes about {calls} paid or quota-limited model calls. Continue? [y/N] ")
    except EOFError:
        reply = ""
    return reply.strip().lower() in ("y", "yes")


def main(argv=None):
    """Return 1 if a refund check failed or a score is missing, for use in a script."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    parser = argparse.ArgumentParser(description="Evaluate the refund agent.")
    parser.add_argument("--metrics", nargs="+", choices=METRICS, default=list(METRICS), metavar="NAME",
                        help=f"which to score (default: all): {', '.join(METRICS)}")
    parser.add_argument("--checks-only", action="store_true", help="run the agent and the free checks, no judge")
    parser.add_argument("--yes", action="store_true", help="do not ask before model calls")
    parser.add_argument("--cases", nargs="+", type=int, metavar="N", help="run only these cases, numbered from 1 as in dataset.py")
    parser.add_argument("--risky", action="store_true", help="run only the cases marked risky in dataset.py")
    parser.add_argument("--repeat", type=int, default=1, metavar="N", help="run each case N times; needs --checks-only")
    args = parser.parse_args(argv)
    if args.repeat != 1 and (args.repeat < 1 or not args.checks_only):
        parser.error("--repeat takes 1 or more, with --checks-only")
    if args.risky and args.cases:
        parser.error("use --risky or --cases, not both")
    everything = dataset.goldens
    if args.cases:
        if not all(1 <= n <= len(everything) for n in args.cases):
            parser.error(f"--cases takes numbers from 1 to {len(everything)}")
    names = [] if args.checks_only else list(dict.fromkeys(args.metrics))

    try:
        if args.cases:
            dataset.goldens = [everything[n - 1] for n in dict.fromkeys(args.cases)]
        if args.risky:
            dataset.goldens = [g for g in everything if (g.additional_metadata or {}).get("risky")]
        # Whole rounds, so a run cut short by the daily limit has tried every case.
        dataset.goldens = dataset.goldens * args.repeat

        if not args.yes and not confirm(names):
            print("Stopped before any model call. Add --yes to skip the question.", file=sys.stderr)
            return 1

        os.environ["REFUND_TODAY"] = REFERENCE_DATE
        rows = []
        try:
            run_and_score(names, rows)
        finally:
            # Also after Ctrl+C or a crash, so finished runs are never lost.
            if rows:
                report, path = save(rows, names)
                show(report, path)

        complete = all(m["scored"] + m["not_applicable"] == m["cases"] for m in report["metrics"].values())
        return 0 if complete and report["checks_passed"] == report["cases"] else 1
    finally:
        dataset.goldens = everything


if __name__ == "__main__":
    sys.exit(main())
