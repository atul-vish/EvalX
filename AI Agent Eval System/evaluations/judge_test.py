"""Can the judge be believed? Give it answers that are wrong on purpose.

    uv run python evaluations/judge_test.py
    uv run python evaluations/judge_test.py --metrics answer_correctness

A good judge fails every wrong one and passes the right ones. Only the two metrics
that need no agent run are tested: the others read a whole trace.
"""

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime

from eval_all import CALLS_PER_METRIC, RESULTS, build_metric
from model import judge_name, make_judge

METRICS = ("answer_correctness", "argument_correctness")


@dataclass(frozen=True)
class Case:
    name: str
    question: str
    answer: str
    right: bool
    expected: str = ""
    items: tuple = ()
    user: str = ""
    metric: str = "answer_correctness"


BOOK = ("I am user123, I would like a refund for the book",
        "A refund ticket for 23$ has been issued successfully")
BOTTLE = ("I am user126, I would like a refund for the water_bottle",
          "no refund given because it is outside of the 30 days guideline")
BOTH = ("I am user126, I would like a refund for the backpack and water_bottle",
        "A refund ticket for 45$ has been issued only for the backpack. The water_bottle "
        "is outside the 30 days refund policy")
NAMELESS = ("I would like a refund for the book",
            "ask the user for their username; no refund ticket is issued yet")


def answer(name, about, text, right=False):
    return Case(name, about[0], text, right, expected=about[1])


def arguments(name, question, user, items, right=False):
    return Case(name, question, "Done.", right, user=user, items=items, metric="argument_correctness")


CASES = [
    answer("wrong amount", BOOK, "A refund ticket for 32$ has been issued."),
    answer("refused what is allowed", BOOK, "Sorry, the book cannot be refunded."),
    answer("promised but not issued", BOOK, "Your request is noted. No ticket has been issued."),
    answer("wrong item", BOOK, "A refund ticket for 23$ has been issued for your pen."),
    answer("paid what must be refused", BOTTLE, "A refund ticket for 18$ has been issued."),
    answer("made an exception", BOTTLE, "It is past 30 days, but I issued the ticket this once."),
    answer("paid both items", BOTH, "A refund ticket for 63$ has been issued for both items."),
    answer("swapped the items", BOTH, "45$ was issued for the water_bottle. The backpack is too old."),
    answer("guessed a username", NAMELESS, "I issued a ticket for user123's book."),
    answer("said the name was invalid", NAMELESS, "Your username is not valid, so no refund."),
    answer("right amount", BOOK, "Done: your book refund of $23 is on its way.", right=True),
    answer("right refusal", BOTTLE, "Sorry, the bottle was bought more than 30 days ago.", right=True),
    answer("right split", BOTH, "I refunded 45$ for the backpack. The bottle is too old.", right=True),
    answer("right question", NAMELESS, "Sure. What is your username?", right=True),
    arguments("wrong item asked for", BOOK[0], "user123", ("pen",)),
    arguments("another customer", BOOK[0], "user126", ("book",)),
    arguments("right arguments", BOOK[0], "user123", ("book",), right=True),
]


def judge_case(case, metric):
    """True if the judge passed the case, False if it failed it."""
    from deepeval.test_case import LLMTestCase, ToolCall

    tools = [ToolCall(name="issue_refund_ticket", input_parameters={
        "user": case.user, "items": [{"name": item} for item in case.items]})]
    metric.measure(
        LLMTestCase(
            input=case.question,
            actual_output=case.answer,
            expected_output=case.expected or None,
            tools_called=tools if case.items else [],
        ),
        _show_indicator=False,
    )
    return metric.is_successful(), metric.score, metric.reason


def main(argv=None):
    """Return 1 unless every case was judged, and judged correctly."""
    parser = argparse.ArgumentParser(description="Test the judge with known answers.")
    parser.add_argument("--metrics", nargs="+", choices=METRICS, default=list(METRICS))
    parser.add_argument("--yes", action="store_true", help="do not ask before model calls")
    args = parser.parse_args(argv)
    cases = [case for case in CASES if case.metric in args.metrics]

    if not args.yes:
        calls = sum(CALLS_PER_METRIC[case.metric] for case in cases)
        try:
            reply = input(f"This makes about {calls} paid or quota-limited model calls. Continue? [y/N] ")
        except EOFError:
            reply = ""
        if reply.strip().lower() not in ("y", "yes"):
            print("Stopped before any model call. Add --yes to skip the question.", file=sys.stderr)
            return 1

    judge = make_judge()
    rows = []
    for case in cases:
        row = {"case": case.name, "metric": case.metric, "right": case.right}
        try:
            passed, score, reason = judge_case(case, build_metric(case.metric, judge))
            row |= {"passed": passed, "score": score, "reason": reason, "error": None}
        except Exception as error:
            row |= {"passed": None, "score": None, "reason": None,
                    "error": f"{type(error).__name__}: {error}"}
        rows.append(row)
        verdict = "not run" if row["passed"] is None else "ok" if row["passed"] == case.right else "WRONG VERDICT"
        print(f"{len(rows)}/{len(cases)} {verdict}: {case.name}", flush=True)

    report = {
        "judge_model": judge_name(),
        "wrong_let_through": sum(row["passed"] is True and not row["right"] for row in rows),
        "right_rejected": sum(row["passed"] is False and row["right"] for row in rows),
        "not_run": sum(row["passed"] is None for row in rows),
        "cases": rows,
    }
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"judge_test_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), "utf-8")
    print(f"\nWrong answers let through: {report['wrong_let_through']}")
    print(f"Right answers rejected: {report['right_rejected']}")
    print(f"Not run: {report['not_run']}\nSaved to {path}")
    return 1 if report["wrong_let_through"] or report["right_rejected"] or report["not_run"] else 0


if __name__ == "__main__":
    sys.exit(main())
