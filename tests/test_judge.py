"""Choosing the judge model, and staying within Gemini's free limits."""

import json

import httpx
import httpx2
import pytest
from conftest import CONFIG
from deepeval.models import GeminiModel
from google.genai import errors

from evalx import gemini
from evalx.cli import main
from evalx.config import EvalxError, load_project
from test_cli import answers, read_rows, v2_answers, write_rows  # noqa: F401

JUDGE = '\n[judge]\nmodel = "gemini-3.5-flash-lite"\n'


def api_error(code, quota=""):
    body = {"error": {"code": code, "message": "no", "status": "X", "details": quota}}
    kind = errors.ServerError if code >= 500 else errors.ClientError
    return kind(code, body)


@pytest.fixture
def replies(monkeypatch):
    """Scripted Gemini replies; an exception is raised instead of returned."""
    script, waits = [], []

    def generate(self, prompt, schema=None, audio=None):
        reply = script.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply, None

    monkeypatch.setattr(GeminiModel, "generate", generate)
    monkeypatch.setattr(gemini.time, "sleep", waits.append)
    script_and_waits = script, waits
    return script_and_waits


def make_model():
    return gemini.PacedGemini(model="gemini-3.5-flash-lite", api_key="test")


def test_calls_are_spaced_out(replies):
    script, waits = replies
    script += ["a", "b"]
    model = make_model()

    assert [model.generate("p")[0], model.generate("p")[0]] == ["a", "b"]
    assert len(waits) == 1 and 4 < waits[0] <= gemini.SECONDS_BETWEEN_CALLS


@pytest.mark.parametrize(
    "trouble", [api_error(429), api_error(503), httpx.ReadTimeout("slow"), httpx2.ReadTimeout("slow"), None]
)
def test_passing_trouble_is_retried(replies, trouble):
    script, waits = replies
    script += [trouble, "ok"]

    assert make_model().generate("p")[0] == "ok"
    assert gemini.RETRY_WAITS[0] in waits


def test_an_answer_has_time_for_every_pause(monkeypatch):
    from deepeval.utils import get_per_task_timeout_seconds

    # Registered first so that the value make_model sets is removed again.
    monkeypatch.setenv("DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE", "")
    monkeypatch.delenv("DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE")
    make_model()

    assert get_per_task_timeout_seconds() == gemini.ANSWER_TIMEOUT_SECONDS


def test_daily_limit_stops_at_once(replies):
    script, _ = replies
    script += [api_error(429, "GenerateRequestsPerDayPerProjectPerModel"), "unused"]

    with pytest.raises(EvalxError, match="daily limit"):
        make_model().generate("p")
    assert script == ["unused"]


def test_bad_key_is_not_retried(replies):
    script, _ = replies
    script += [api_error(400), "unused"]

    with pytest.raises(EvalxError, match="400"):
        make_model().generate("p")
    assert script == ["unused"]


def test_judge_is_read_from_the_configuration(project):
    assert load_project().versions["v1"].judge == "openai-default"

    (project / "evalx.toml").write_text(CONFIG + JUDGE, "utf-8")
    assert load_project().versions["v1"].judge == "gemini-3.5-flash-lite"


@pytest.mark.parametrize("text", ["[judge]\n", '[judge]\nmodel = "gpt-9"\n', "judge = 1\n"])
def test_unknown_judge_is_refused(project, capsys, text):
    (project / "evalx.toml").write_text(text + CONFIG, "utf-8")

    assert main(["save", "v1"]) == 1
    assert "[judge]" in capsys.readouterr().err


def test_scores_from_two_judges_are_not_mixed(project, v2_answers, judge, capsys):  # noqa: F811
    assert main(["score", "v2", "--yes"]) == 0
    row = read_rows(v2_answers / "evaluated_results2.jsonl")[0]
    assert row["judge"] == "openai-default"

    (project / "evalx.toml").write_text(CONFIG + JUDGE, "utf-8")
    judge.prompts.clear()

    assert main(["score", "v2", "--yes"]) == 1
    assert judge.prompts == {}


def test_reports_from_two_judges_are_not_compared(project, judge, capsys):
    for label, k in (("v1", 3), ("v2", 1)):
        folder = project / f"reruns/{label} (k{k})"
        write_rows(folder / f"results{label[1]}.jsonl", answers(project, label, k))
        assert main(["score", label, "--yes"]) == 0
        assert main(["save", label]) == 0

    path = project / "reruns/v1 (k3)/experiment_v1.jsonl"
    report = json.loads(path.read_text("utf-8"))
    path.write_text(json.dumps({**report, "judge": "another"}), "utf-8")

    assert main(["compare", "v1", "v2"]) == 1
    assert "different judge" in capsys.readouterr().err


def test_saved_reports_name_their_judge(project, judge):
    (project / "evalx.toml").write_text(CONFIG + JUDGE, "utf-8")
    folders = {"v1": "v1 (k3)", "v2": "v2 (k1)"}

    for label, k in (("v1", 3), ("v2", 1)):
        folder = project / "reruns" / folders[label]
        write_rows(folder / f"results{label[1]}.jsonl", answers(project, label, k))
        assert main(["score", label, "--yes"]) == 0
        assert main(["save", label]) == 0

        report = json.loads((folder / f"experiment_{label}.jsonl").read_text("utf-8"))
        assert report["judge"] == "gemini-3.5-flash-lite"

    assert main(["compare", "v1", "v2"]) == 0

    comparison = json.loads(
        (project / "reruns/experiment_comparison.json").read_text("utf-8")
    )
    assert {name: e["judge"] for name, e in comparison["experiments"].items()} == {
        name: "gemini-3.5-flash-lite" for name in folders.values()
    }


def test_old_reports_do_not_get_a_guessed_judge(project):
    assert main(["compare", "--old"]) == 0

    comparison = json.loads(
        (project / "experiment_comparison_final.json").read_text("utf-8")
    )
    assert {e["judge"] for e in comparison["experiments"].values()} == {None}
