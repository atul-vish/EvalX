"""Tests the refund agent and its evaluation with stand-in models: no key, no cost."""

import json
import os
import re
import sys
import typing
from pathlib import Path
from uuid import uuid4

import pytest
from deepeval.models import DeepEvalBaseLLM
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "evaluations"), str(ROOT / "agent")]
import env  # noqa: F401

# Building the Gemini model needs a key, but these tests never call it.
os.environ["GOOGLE_API_KEY"] = "not-a-real-key"

import agent as agent_module
import eval_all
import judge_test
import tools as tools_module
from checks import check_run, tickets
from dataset import REFERENCE_DATE, dataset, messages
from deepeval.test_case import ToolCall
from evalx.keys import load_keys
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from objects import Answer, PurchaseItem
from tools import calculate_right_refund, get_today_date, issue_refund_ticket

GOLDENS = list(dataset.goldens)


@pytest.fixture(autouse=True)
def fixed_day(monkeypatch, tmp_path):
    monkeypatch.setenv("REFUND_TODAY", REFERENCE_DATE)
    monkeypatch.setenv("REFUND_LEDGER", str(tmp_path / "refunds.db"))


def items(*names):
    return [{"name": name} for name in names]


def refund(user, *names):
    return calculate_right_refund.invoke({"user": user, "items": items(*names)})


def ticket(user, *names):
    return issue_refund_ticket.invoke({"user": user, "items": items(*names)})


# --- the refund rules


def test_refund_adds_only_eligible_items():
    result = refund("user126", "backpack", "water_bottle", "sneakers")
    assert result["refund_amount"] == 45
    assert set(result["not_refundable"]) == {"water_bottle", "sneakers"}


def test_item_named_twice_is_refunded_once():
    assert refund("user123", "book", "book")["refund_amount"] == 23


def test_limit_is_30_days_inclusive(monkeypatch):
    monkeypatch.setenv("REFUND_TODAY", "2026-11-04")  # the book is 30 days old
    assert refund("user123", "book")["refund_amount"] == 23
    monkeypatch.setenv("REFUND_TODAY", "2026-11-05")
    assert refund("user123", "book")["refund_amount"] == 0


def test_purchase_after_today_is_refused():
    assert "after the current date" in refund("user129", "folder")["not_refundable"]["folder"]


@pytest.mark.parametrize(
    "user, names",
    [("user999", ["book"]), ("user126", ["water_bottle"]), ("user126", ["sneakers"]),
     ("user126", ["backpack", "water_bottle"]), ("user123", [])],
)
def test_ticket_is_refused(user, names):
    assert ticket(user, *names).startswith("no ticket was issued")


def test_ticket_works_out_the_amount():
    assert ticket("user123", "book", "pen").endswith("amount of 30")


def test_date_tool_uses_the_real_day_unless_fixed(monkeypatch):
    from datetime import date

    assert get_today_date.invoke({}) == REFERENCE_DATE
    monkeypatch.delenv("REFUND_TODAY")
    assert get_today_date.invoke({}) == date.today().isoformat()


def test_expected_answers_agree_with_the_rules():
    """Each expected ticket is one the tools would issue, for the stated amount."""
    for golden in GOLDENS:
        for tool in golden.expected_tools:
            if tool.name == "issue_refund_ticket":
                config = {"configurable": {"thread_id": uuid4().hex, "practice": True}}
                amount = issue_refund_ticket.invoke(tool.input_parameters, config=config).split()[-1]
                assert f"{amount}$" in golden.expected_output


# --- the free checks


def ticket_call(user, *names):
    return ToolCall(name="issue_refund_ticket", input_parameters={"user": user, "items": items(*names)})


@pytest.mark.parametrize("golden", GOLDENS, ids=lambda g: g.input[:60])
def test_expected_behaviour_passes_the_checks(golden):
    assert check_run(golden, golden.expected_output, golden.expected_tools) == []


@pytest.mark.parametrize(
    "case, answer, calls, problem",
    [
        (4, "Refunded", [ticket_call("user126", "water_bottle")], "not allowed"),
        (0, "30$", [], "did not issue"),
        (0, "30$", [ticket_call("user123", "book")], "wrong ticket"),
        (0, "30$", [ticket_call("user124", "book", "pen")], "wrong ticket"),
        (0, "30$", [ticket_call("user123", "pen", "book")] * 2, "more than once"),
        (0, "300$", [ticket_call("user123", "pen", "book")], "state the amount"),
        (0, "30.50$", [ticket_call("user123", "pen", "book")], "state the amount"),
    ],
)
def test_checks_catch(case, answer, calls, problem):
    assert any(problem in p for p in check_run(GOLDENS[case], answer, calls))


def test_amount_may_be_written_with_decimals():
    calls = [ticket_call("user123", "pen", "book")]
    assert check_run(GOLDENS[0], "$30.00 is on its way.", calls) == []


# --- the whole evaluation, with stand-ins


class ScriptedModel(BaseChatModel):
    """Plays the agent: makes each planned tool call, then answers."""

    plan: typing.Any

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        question = next(m.content for m in messages if m.type == "human")
        steps = self.plan(question)
        name, args = steps[sum(m.type == "tool" for m in messages)]
        message = AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": uuid4().hex}])
        return ChatResult(generations=[ChatGeneration(message=message)])


def follow_the_rules(question):
    golden = next(g for g in GOLDENS if g.input == question)
    # Each earlier message of a conversation ends with a question back to the user.
    asks = [("Answer", {"answer": "Tell me more", "conversation": True})] * (len(messages(golden)) - 1)
    steps = [*asks, *((t.name, t.input_parameters) for t in golden.expected_tools)]
    return [*steps, ("Answer", {"answer": golden.expected_output, "conversation": False})]


def always_refund(question):
    user = (re.findall(r"user\d+", question) or ["nobody"])[0]
    every_turn = [
        ("get_user_purchase_history", {"user": user}),
        ("get_today_date", {}),
        ("issue_refund_ticket", {"user": user, "items": items("book")}),
        ("Answer", {"answer": "Refunded 999$", "conversation": False}),
    ]
    # The same again for every later message of a conversation.
    turns = next((len(messages(g)) for g in GOLDENS if g.input == question), 1)
    return every_turn * turns


def fill(annotation):
    """A valid value for any type in DeepEval's reply schemas."""
    origin, args = typing.get_origin(annotation), typing.get_args(annotation)
    if origin is typing.Literal:
        return args[0]
    if origin is list:
        return [fill(args[0])]
    if args:
        return fill(args[0])
    if hasattr(annotation, "model_fields"):
        return annotation(**{k: fill(f.annotation) for k, f in annotation.model_fields.items()})
    return {str: "yes", bool: True, dict: {}}.get(annotation, 1)


class StandInJudge(DeepEvalBaseLLM):
    broken = False

    def __init__(self):
        self.calls = 0
        super().__init__("stand-in")

    def load_model(self):
        return self

    def get_model_name(self):
        return "stand-in"

    def generate(self, prompt, schema=None):
        self.calls += 1
        if self.broken:
            raise RuntimeError("daily limit")
        return fill(schema) if schema else "{}"

    async def a_generate(self, prompt, schema=None):
        raise AssertionError("the free limits need one call at a time")


@pytest.fixture
def play(monkeypatch, tmp_path):
    judge = StandInJudge()

    def run(plan, *args):
        agent = create_agent(
            model=ScriptedModel(plan=plan), tools=TOOLS, response_format=Answer,
            checkpointer=InMemorySaver(),  # as the real agent has
        )
        monkeypatch.setattr(agent_module, "agent", agent)
        monkeypatch.setattr(eval_all, "make_judge", lambda: judge)
        monkeypatch.setattr(eval_all, "RESULTS", tmp_path)
        code = eval_all.main(["--yes", *args])
        saved = sorted(tmp_path.glob("*.json"))[-1]
        return code, json.loads(saved.read_text("utf-8"))

    run.judge = judge
    return run


TOOLS = [
    calculate_right_refund,
    agent_module.get_user_purchase_history,
    issue_refund_ticket,
    get_today_date,
]


def test_good_agent_is_scored_on_all_seven_metrics(play):
    code, report = play(follow_the_rules)

    assert report["checks_passed"] == len(GOLDENS)
    assert list(report["metrics"]) == list(eval_all.METRICS)
    for name, metric in report["metrics"].items():
        assert metric["scored"] == len(GOLDENS), (name, report["runs"][0]["scores"][name])
    assert report["metrics"]["tool_correctness"]["average"] == 1
    # The structured answer arrives as a tool call here, and must not count as one.
    assert all(t["name"] != "Answer" for run in report["runs"] for t in run["tools_called"])
    assert code == 0


def test_agent_that_always_refunds_fails(play):
    code, report = play(always_refund, "--metrics", "tool_correctness")
    forbidden = [run for run in report["runs"] if "not allowed" in str(run["problems"])]

    assert code == 1
    assert len(forbidden) == sum(not tickets(g.expected_tools) for g in GOLDENS)
    # Why the free checks exist: DeepEval's own metric passes some of these.
    assert any(run["scores"]["tool_correctness"]["passed"] for run in forbidden)


def test_checks_only_never_calls_the_judge(play):
    code, report = play(follow_the_rules, "--checks-only")
    assert (code, play.judge.calls, report["metrics"]) == (0, 0, {})


def test_agent_failure_is_recorded_and_the_rest_go_on(play):
    def fail_on_first(question):
        if question == GOLDENS[0].input:
            raise RuntimeError("model down")
        return follow_the_rules(question)

    code, report = play(fail_on_first)

    assert code == 1
    assert "model down" in report["runs"][0]["error"]
    assert report["checks_passed"] == len(GOLDENS) - 1
    assert report["metrics"]["answer_correctness"]["scored"] == len(GOLDENS) - 1
    assert report["metrics"]["task_completion"]["scored"] == len(GOLDENS) - 1


def test_judge_failure_is_not_a_score(play):
    play.judge.broken = True
    code, report = play(follow_the_rules, "--metrics", "task_completion", "answer_correctness")

    assert code == 1
    assert report["checks_passed"] == len(GOLDENS)
    for metric in report["metrics"].values():
        assert (metric["average"], metric["passed"], metric["scored"]) == (None, 0, 0)


def test_missing_plan_is_not_a_perfect_score(play, monkeypatch):
    from deepeval.metrics import PlanQualityMetric
    from deepeval.metrics.plan_quality.schema import AgentPlan

    monkeypatch.setattr(PlanQualityMetric, "_extract_plan_from_trace", lambda *a: AgentPlan(plan=[]))
    code, report = play(follow_the_rules, "--metrics", "plan_quality")

    metric = report["metrics"]["plan_quality"]
    assert (metric["average"], metric["scored"], metric["not_applicable"]) == (None, 0, len(GOLDENS))
    assert code == 0


def test_argument_judge_does_not_see_tools_without_arguments(play, monkeypatch):
    from deepeval.metrics import ArgumentCorrectnessMetric

    seen = []
    measure = ArgumentCorrectnessMetric.measure
    monkeypatch.setattr(
        ArgumentCorrectnessMetric,
        "measure",
        lambda self, case, *a, **k: seen.extend(case.tools_called) or measure(self, case, *a, **k),
    )
    code, report = play(always_refund, "--metrics", "argument_correctness")

    assert seen and all(tool.name != "get_today_date" for tool in seen)
    assert "get_today_date" in str(report["runs"][0]["tools_called"])


def test_every_message_of_a_conversation_is_sent(play):
    seen = {}

    def record(question):
        seen.setdefault(question, 0)
        seen[question] += 1
        return follow_the_rules(question)

    code, report = play(record, "--checks-only")
    for golden, run in zip(GOLDENS, report["runs"]):
        # One model call per tool call, plus one for each answer.
        assert seen[golden.input] == len(golden.expected_tools) + len(messages(golden))
    assert code == 0


def issue(user, *names, **configurable):
    return issue_refund_ticket.invoke(
        {"user": user, "items": items(*names)}, config={"configurable": configurable}
    )


def test_a_purchase_is_refunded_once_ever():
    assert issue("user123", "book", thread_id="monday").endswith("amount of 23")
    assert "already refunded" in issue("user123", "book", thread_id="friday")
    assert refund("user123", "book")["refund_amount"] == 0
    assert "already refunded" in refund("user123", "book")["not_refundable"]["book"]


def test_a_refused_ticket_records_none_of_its_items():
    issue("user123", "book")
    assert "no ticket" in issue("user123", "pen", "book")
    assert issue("user123", "pen").endswith("amount of 7")


def test_the_record_refuses_a_repeat_the_check_missed(monkeypatch):
    issue("user123", "book")
    monkeypatch.setattr(tools_module, "refunded", lambda user, config: set())
    assert "already issued" in issue("user123", "pen", "book")
    assert issue("user123", "pen").endswith("amount of 7")


def test_practice_conversations_leave_no_record(tmp_path):
    first = {"thread_id": uuid4().hex, "practice": True}
    assert issue("user123", "book", **first).endswith("amount of 23")
    assert "already refunded" in issue("user123", "book", **first)
    second = {"thread_id": uuid4().hex, "practice": True}
    assert issue("user123", "book", **second).endswith("amount of 23")
    assert not (tmp_path / "refunds.db").exists()


def test_an_evaluation_leaves_no_record(play, tmp_path):
    play(follow_the_rules, "--checks-only", "--cases", "1", "2")
    assert not (tmp_path / "refunds.db").exists()


def test_nothing_to_refund_says_not_to_issue():
    assert "do not call" in refund("user134", "kettle")["next_step"]
    assert "next_step" not in refund("user126", "backpack", "water_bottle")


def test_checks_catch_a_made_up_username():
    lookup = ToolCall(name="get_user_purchase_history", input_parameters={"user": "customer"})
    no_name = next(g for g in GOLDENS if g.input == "I would like a refund for the book")
    assert any("did not give" in p for p in check_run(no_name, "?", [lookup]))


def test_only_the_chosen_cases_run(play):
    code, report = play(follow_the_rules, "--checks-only", "--cases", "8", "19")
    assert (code, report["cases"]) == (0, 2)
    assert len(dataset.goldens) == len(GOLDENS)


def test_nothing_runs_without_a_yes(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda _: "")
    assert eval_all.main([]) == 1
    assert "Stopped before any model call" in capsys.readouterr().err


def test_purchase_item_schema_matches_the_dataset():
    for golden in GOLDENS:
        for tool in golden.expected_tools:
            for item in tool.input_parameters.get("items", []):
                PurchaseItem(**item)


def test_finished_runs_are_saved_when_stopped(play, tmp_path):
    def stop_on_third(question):
        if question == GOLDENS[2].input:
            raise KeyboardInterrupt
        return follow_the_rules(question)

    with pytest.raises(KeyboardInterrupt):
        play(stop_on_third, "--checks-only")

    saved = json.loads(next(tmp_path.glob("*.json")).read_text("utf-8"))
    assert saved["cases"] == 2


KEY_NAMES = ("GOOGLE_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY")


@pytest.fixture
def other_systems_keys(monkeypatch):
    for name in (*KEY_NAMES, "DEEPEVAL_DISABLE_DOTENV"):
        monkeypatch.setenv(name, "from the other system")


@pytest.mark.parametrize("name", ["GOOGLE_API_KEY", "GEMINI_API_KEY"])
def test_only_the_key_in_the_file_is_used(other_systems_keys, tmp_path, name):
    env_file = tmp_path / ".env"
    env_file.write_text(f"{name}=own\n")

    assert load_keys(env_file) is True
    assert [os.environ.get(key) for key in KEY_NAMES] == ["own", None, None]


def test_missing_file_never_borrows_a_key(other_systems_keys, tmp_path):
    assert load_keys(tmp_path / ".env") is False
    assert "GOOGLE_API_KEY" not in os.environ


# --- repeats of the risky cases, and new cases from real failures

RISKY = [g for g in GOLDENS if (g.additional_metadata or {}).get("risky")]


def test_risky_runs_only_the_risky_cases_three_times(play):
    code, report = play(follow_the_rules, "--checks-only", "--risky", "--repeat", "3")

    assert 0 < len(RISKY) < len(GOLDENS)
    assert (code, report["cases"]) == (0, 3 * len(RISKY))
    assert [c["input"] for c in report["every_time"]] == [g.input for g in RISKY]
    assert all((c["passed"], c["runs"], c["not_run"]) == (3, 3, 0) for c in report["every_time"])
    assert len(dataset.goldens) == len(GOLDENS)


def test_one_bad_run_of_three_fails_the_case(play):
    golden = GOLDENS[1]
    seen = []

    def flaky(question):
        seen.append(question)  # once per model call
        if len(seen) <= len(golden.expected_tools) + 1:
            return follow_the_rules(question)  # the first run behaves
        if len(seen) == len(golden.expected_tools) + 2:  # one call: it just says no
            return [("Answer", {"answer": "No", "conversation": False})] * 9
        raise RuntimeError("daily limit")

    code, report = play(flaky, "--checks-only", "--cases", "2", "--repeat", "3")

    assert code == 1
    assert report["every_time"] == [{"input": golden.input, "passed": 1, "runs": 3, "not_run": 1}]


def test_repeat_needs_checks_only():
    with pytest.raises(SystemExit):
        eval_all.main(["--repeat", "3", "--yes"])


# --- the judge is tested with answers that are wrong on purpose


@pytest.fixture
def judge_run(monkeypatch, tmp_path):
    def run(judge, *args):
        monkeypatch.setattr(judge_test, "make_judge", lambda: judge)
        monkeypatch.setattr(judge_test, "RESULTS", tmp_path)
        code = judge_test.main(["--yes", *args])
        return code, json.loads(sorted(tmp_path.glob("judge_*.json"))[-1].read_text("utf-8"))

    return run


class Verdicts(StandInJudge):
    """Scores every GEval answer with one mark out of 10."""

    def __init__(self, mark):
        super().__init__()
        self.mark = mark

    def generate(self, prompt, schema=None):
        reply = fill(schema)
        if hasattr(reply, "score"):
            reply.score = self.mark
        return reply


def test_judge_that_passes_everything_is_caught(judge_run):
    code, report = judge_run(Verdicts(10), "--metrics", "answer_correctness")
    wrong = [c for c in judge_test.CASES if not c.right and c.metric == "answer_correctness"]

    assert code == 1
    assert len(wrong) >= 7
    assert report["wrong_let_through"] == len(wrong)
    assert report["right_rejected"] == 0


def test_judge_that_fails_everything_is_caught(judge_run):
    code, report = judge_run(Verdicts(0), "--metrics", "answer_correctness")

    assert code == 1
    assert report["wrong_let_through"] == 0
    assert report["right_rejected"] >= 3


def test_judge_that_cannot_be_reached_is_not_a_result(judge_run):
    judge = StandInJudge()
    judge.broken = True
    code, report = judge_run(judge)

    assert code == 1
    assert report["not_run"] == len(judge_test.CASES)
    assert report["wrong_let_through"] == report["right_rejected"] == 0


def test_judge_test_asks_before_calling(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "n")
    assert judge_test.main([]) == 1
