"""The evalx command, run the way a person runs it, with the models replaced."""

import json
import os
import runpy
import sys

import pytest
from conftest import PENGUIN, CONFIG

from evalx.cli import main

QUESTIONS = 3


def read_rows(path):
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), "utf-8")


def answers(project, label="v2", k=1, context=("RETRIEVED CHUNK",)):
    """Answers as `evalx run` saves them, one per question in the dataset."""
    return [
        {
            "version": label,
            "retriever_k": k,
            **row,
            "actual_answer": "An answer.",
            "context": list(context),
            "searches": [],
        }
        for row in read_rows(project / "eval_dataset.jsonl")
    ]


@pytest.fixture
def v2_answers(project):
    write_rows(project / "reruns/v2 (k1)/results2.jsonl", answers(project))
    return project / "reruns/v2 (k1)"


def test_all_goes_from_questions_to_a_comparison(rag, project, judge):
    old_reports = {p: p.read_bytes() for p in (project / "versions").rglob("*.jsonl")}

    assert main(["all", "--yes"]) == 0

    comparison = json.loads(
        (project / "reruns/experiment_comparison.json").read_text("utf-8")
    )
    assert {
        name: (data["retriever_k"], data["test_cases"])
        for name, data in comparison["experiments"].items()
    } == {"v1 (k3)": (3, 3), "v2 (k1)": (1, 3), "v3 (k2)": (2, 3)}
    # Every score is perfect here, so the tie goes to the smallest K.
    assert comparison["overall_recommendation"]["experiment"] == "v2 (k1)"
    assert old_reports == {p: p.read_bytes() for p in old_reports}


def test_each_step_can_be_run_alone(rag, project, judge):
    folder = project / "reruns/v3 (k2)"

    assert main(["run", "v3", "--yes"]) == 0
    assert {len(row["context"]) for row in read_rows(folder / "results3.jsonl")} == {2}

    assert main(["score", "v3", "--yes"]) == 0
    assert read_rows(folder / "evaluated_results3.jsonl")[0]["faithfulness"] == 1.0

    assert main(["save", "v3"]) == 0
    report = json.loads((folder / "experiment_v3.jsonl").read_text("utf-8"))
    assert report["experiment"] == "experiment_v3_k2"
    assert report["results"]["correctness"] == {
        "average_score": 1.0,
        "evaluated": 3,
        "passed": 3,
        "failed": 0,
        "unevaluated": 0,
        "pass_rate": 100.0,
    }


def test_a_new_version_needs_only_a_line_of_configuration(rag, project):
    (project / "evalx.toml").write_text(
        CONFIG + "wide-search = { retriever_k = 5 }\n", "utf-8"
    )

    assert main(["run", "wide-search", "--yes"]) == 0

    folder = project / "reruns/wide-search (k5)"
    rows = read_rows(folder / "resultswide-search.jsonl")
    assert {len(row["context"]) for row in rows} == {5}


def test_only_the_rag_systems_own_key_is_used(project, v2_answers, judge, monkeypatch, tmp_path_factory):
    own = tmp_path_factory.mktemp("rag_system") / ".env"
    own.write_text("GOOGLE_API_KEY=own\n")
    monkeypatch.setattr("evalx.keys.RAG_ENV", own)
    (project / ".env").write_text("GOOGLE_API_KEY=parent\n")
    (project / "pdfs/.env").write_text("GOOGLE_API_KEY=current\n")
    monkeypatch.chdir(project / "pdfs")

    assert main(["score", "v2", "--yes"]) == 0

    assert os.environ["GOOGLE_API_KEY"] == "own"


def test_command_works_from_a_subfolder(project, v2_answers, judge, monkeypatch):
    monkeypatch.chdir(project / "pdfs")

    assert main(["score", "v2", "--yes"]) == 0

    assert (v2_answers / "evaluated_results2.jsonl").exists()


@pytest.mark.parametrize("reply, code", [("n", 1), ("", 1), ("y", 0)])
def test_paid_steps_ask_first(v2_answers, judge, monkeypatch, capsys, reply, code):
    asked = []
    monkeypatch.setattr("builtins.input", lambda text: asked.append(text) or reply)

    assert main(["score", "v2"]) == code

    assert "33 paid" in asked[0]  # 3 answers, about 11 judge calls each
    assert bool(judge.prompts) == (code == 0)


def test_paid_steps_do_not_start_when_nobody_can_answer(v2_answers, judge, monkeypatch):
    def no_terminal(text):
        raise EOFError

    monkeypatch.setattr("builtins.input", no_terminal)

    assert main(["score", "v2"]) == 1
    assert judge.prompts == {}


def test_finished_steps_are_not_paid_for_again(rag, project, judge, monkeypatch):
    main(["all", "--yes"])
    before = {p: p.read_bytes() for p in (project / "reruns").rglob("*results*")}
    judge.prompts.clear()

    def must_not_ask(text):
        raise AssertionError("nothing is left to pay for")

    monkeypatch.setattr("builtins.input", must_not_ask)

    assert main(["all"]) == 0
    assert judge.prompts == {}
    assert before == {p: p.read_bytes() for p in before}


def test_answering_resumes_after_a_failure(rag, project, monkeypatch):
    real_ask, asked = rag.ask, []

    def out_of_credits(question, k):
        asked.append(question)
        if len(asked) == 2:
            raise RuntimeError("no credits remaining")
        return real_ask(question, k=k)

    monkeypatch.setattr(rag, "ask", out_of_credits)
    with pytest.raises(RuntimeError, match="no credits"):
        main(["run", "v2", "--yes"])
    assert not (project / "reruns/v2 (k1)/results2.jsonl").exists()

    assert main(["run", "v2", "--yes"]) == 0

    questions = [r["question"] for r in read_rows(project / "eval_dataset.jsonl")]
    rows = read_rows(project / "reruns/v2 (k1)/results2.jsonl")
    assert [row["question"] for row in rows] == questions
    assert asked == [questions[0], questions[1], questions[1], questions[2]]


def test_scoring_resumes_after_a_failure(v2_answers, judge, project):
    third = answers(project)[2]["question"]
    working_generate = judge.generate

    def out_of_credits(prompt, schema=None):
        if third in prompt:
            raise RuntimeError("no credits remaining")
        return working_generate(prompt, schema)

    judge.generate = out_of_credits
    with pytest.raises(RuntimeError, match="no credits"):
        main(["score", "v2", "--yes"])
    assert not (v2_answers / "evaluated_results2.jsonl").exists()

    judge.generate = working_generate
    judge.prompts.clear()
    assert main(["score", "v2", "--yes"]) == 0

    assert len(read_rows(v2_answers / "evaluated_results2.jsonl")) == QUESTIONS
    assert len(judge.prompts["Truths"]) == 1


def test_correctness_uses_one_rubric_for_all_questions(v2_answers, judge):
    main(["score", "v2", "--yes"])

    assert len(judge.prompts["Steps"]) == 1


def test_answers_to_other_questions_are_refused(v2_answers, project, judge, capsys):
    """After eval_dataset.jsonl changes, old answers must not pass as new ones."""
    rows = read_rows(project / "eval_dataset.jsonl")
    rows[1]["question"] = "A harder question?"
    write_rows(project / "eval_dataset.jsonl", rows)

    assert main(["all", "v2", "--yes"]) == 1

    assert "results2.jsonl" in capsys.readouterr().err
    assert judge.prompts == {}


@pytest.mark.parametrize("name", ["evaluated_results2", "evaluated_results2.partial"])
def test_scores_of_other_answers_are_refused(v2_answers, project, judge, capsys, name):
    stale = [{**row, "actual_answer": "Older."} for row in answers(project)]
    write_rows(v2_answers / f"{name}.jsonl", stale)

    assert main(["score", "v2", "--yes"]) == 1

    assert f"{name}.jsonl" in capsys.readouterr().err
    assert judge.prompts == {}


@pytest.mark.parametrize("wrong", [{"retriever_k": 3}, {"version": "v1"}])
def test_answers_from_another_version_are_refused(v2_answers, project, judge, wrong):
    rows = answers(project)
    rows[1].update(wrong)
    write_rows(v2_answers / "results2.jsonl", rows)

    assert main(["score", "v2", "--yes"]) == 1
    assert judge.prompts == {}


def test_judge_sees_every_retrieved_chunk(project, judge):
    write_rows(
        project / "reruns/v2 (k1)/results2.jsonl",
        answers(project, context=["FIRST CHUNK", "SECOND CHUNK"])[:1],
    )

    main(["score", "v2", "--yes"])

    first, second = judge.prompts["ContextualRelevancyVerdicts"]
    assert "FIRST CHUNK" in first
    assert "SECOND CHUNK" in second
    assert "FIRST CHUNK" in judge.prompts["Truths"][0]
    assert "SECOND CHUNK" in judge.prompts["Truths"][0]


def test_answer_without_a_search_gets_no_context_scores(project, judge):
    folder = project / "reruns/v2 (k1)"
    write_rows(folder / "results2.jsonl", answers(project, context=[]))

    main(["score", "v2", "--yes"])

    row = read_rows(folder / "evaluated_results2.jsonl")[0]
    assert (row["faithfulness"], row["contextual_relevancy"]) == (None, None)
    assert (row["answer_relevancy"], row["correctness"]) == (1.0, 1.0)


def test_model_written_context_is_refused(v2_answers, project, judge, capsys):
    rows = [{**row, "context": "text the model wrote"} for row in answers(project)]
    write_rows(v2_answers / "results2.jsonl", rows)

    assert main(["score", "v2", "--yes"]) == 1
    assert "retrieved chunks" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv, hint",
    [
        (["score", "v1", "--yes"], "evalx run v1"),
        (["save", "v1"], "evalx score v1"),
        (["compare"], "evalx all"),
        (["save", "v9"], "v1, v2, v3"),
    ],
)
def test_mistakes_say_what_to_do(project, capsys, argv, hint):
    assert main(argv) == 1
    assert hint in capsys.readouterr().err


@pytest.mark.parametrize(
    "line",
    [
        "v4 = { retriever_k = 0 }",
        "v4 = { retriever_k = '3' }",
        "v4 = { k = 3 }",
        "'../v4' = { retriever_k = 3 }",
        "v4 = ",
    ],
)
def test_bad_configuration_is_refused(project, capsys, line):
    (project / "evalx.toml").write_text(CONFIG + line, "utf-8")

    assert main(["save", "v1"]) == 1
    assert "evalx.toml" in capsys.readouterr().err


def test_missing_configuration_is_explained(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    assert main(["compare"]) == 1
    assert "evalx.toml" in capsys.readouterr().err


@pytest.mark.parametrize(
    "script, argv, output",
    [
        ("eval_runner.py", ["v2", "--yes"], "reruns/v2 (k1)/results2.jsonl"),
        (
            "eval_all_metrics.py",
            ["v2", "--yes"],
            "reruns/v2 (k1)/evaluated_results2.jsonl",
        ),
        ("compare_experiments.py", [], "experiment_comparison_final.json"),
    ],
)
def test_old_script_names_still_work(
    rag, project, judge, monkeypatch, script, argv, output
):
    if script == "eval_all_metrics.py":
        write_rows(project / "reruns/v2 (k1)/results2.jsonl", answers(project))
    monkeypatch.setattr(sys, "argv", [script, *argv])

    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(str(PENGUIN / script), run_name="__main__")

    assert stopped.value.code == 0
    assert (project / output).exists()
