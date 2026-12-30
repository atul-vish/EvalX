"""The evalx command."""

import argparse
import os
import sys

from . import answers, checks, compare, keys, report, score
from .config import EvalxError, load_project

# Rough model calls per question, for the warning before a paid step.
CALLS_PER_ANSWER = 2
CALLS_PER_SCORE = 11


def build_parser():
    parser = argparse.ArgumentParser(
        prog="evalx",
        description="Run, score, save and compare RAG configurations.",
        epilog="Versions and their K are set in evalx.toml.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    for name, text in {
        "all": "do every step below, skipping what is already done (paid)",
        "run": "ask the RAG every question (paid)",
        "score": "score the answers with DeepEval (paid)",
        "check": "test retrieval, access rules and refusals, without a judge",
        "save": "write each version's JSON report",
        "compare": "compare the reports and recommend a version",
    }.items():
        command = commands.add_parser(name, help=text, description=text)
        command.add_argument(
            "versions", nargs="*", help="such as v1 v3 (default: every version)"
        )
        if name in ("all", "run", "score"):
            command.add_argument(
                "--yes", action="store_true", help="do not ask before paid calls"
            )
        if name == "compare":
            command.add_argument(
                "--old", action="store_true", help="use the old reports in versions/"
            )

    return parser


def count_paid_calls(project, versions, command):
    to_answer = to_score = 0

    for version in versions:
        if command in ("all", "run"):
            to_answer += answers.count_pending(project, version)
        if command == "all" and not version.results_file.exists():
            to_score += sum(map(score.should_judge, answers.make_inputs(project, version)))
        elif command in ("all", "score"):
            to_score += score.count_pending(version)

    return to_answer * CALLS_PER_ANSWER + to_score * CALLS_PER_SCORE


def confirm(calls):
    try:
        reply = input(f"This makes about {calls} paid or quota-limited model calls. Continue? [y/N] ")
    except EOFError:
        reply = ""

    if reply.strip().lower() not in ("y", "yes"):
        raise EvalxError("Stopped before any paid call. Add --yes to skip the question.")


def execute(args):
    project = load_project()
    versions = project.choose(args.versions)

    # Must come before DeepEval or the RAG is imported: both read the key then.
    has_key = keys.load_keys(keys.RAG_ENV)
    if not has_key and args.command in ("all", "run", "score"):
        print(f"evalx: no Google key in {keys.RAG_ENV}", file=sys.stderr)

    # The RAG and DeepEval use files in the current folder.
    os.chdir(project.root)

    if args.command in ("all", "run", "score"):
        calls = count_paid_calls(project, versions, args.command)
        if calls and not args.yes:
            confirm(calls)

    for version in versions:
        if args.command in ("all", "run"):
            answers.run(project, version)
        if args.command == "check" or (
            args.command == "all" and checks.has_labels(project)
        ):
            checks.run(project, version)
        if args.command in ("all", "score"):
            score.run(version)
        if args.command in ("all", "save"):
            report.run(version)

    if args.command == "compare":
        compare.run(project, versions, old=args.old)
    elif args.command == "all":
        # Include versions finished earlier, even if only some were named now.
        everything = project.choose([])
        if sum(version.report_file().exists() for version in everything) > 1:
            compare.run(project, everything)
        else:
            print("\nOnly one version has a report, so there is nothing to compare yet.")


def main(argv=None):
    # A Windows console may not be able to show every character in an answer.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    args = build_parser().parse_args(argv)

    try:
        execute(args)
    except EvalxError as error:
        print(f"evalx: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to carry on.", file=sys.stderr)
        return 130

    return 0
