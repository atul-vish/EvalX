"""Choosing a winner, checked against saved reports and hand-worked numbers."""

import json

import pytest

from evalx.cli import main

METRICS = ["answer_relevancy", "faithfulness", "contextual_relevancy", "correctness"]
FOLDERS = {"v1": "v1 (k3)", "v2": "v2 (k1)", "v3": "v3 (k2)"}
K = {"v1": 3, "v2": 1, "v3": 2}


def save_report(project, label, score, pass_rate, cases=20, **metrics):
    results = dict.fromkeys(METRICS, {"average_score": score, "pass_rate": pass_rate})
    path = project / "reruns" / FOLDERS[label] / f"experiment_{label}.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "retriever_k": K[label],
                "number_of_test_cases": cases,
                "results": {**results, **metrics},
            }
        ),
        "utf-8",
    )


def compared(project):
    path = project / "reruns/experiment_comparison.json"
    return json.loads(path.read_text("utf-8"))


def test_old_reports_can_still_be_compared(project, capsys):
    assert main(["compare", "--old"]) == 0

    new = json.loads(
        (project / "experiment_comparison_final.json").read_text("utf-8")
    )
    # Worked out from the reports in versions/.
    assert {
        name: scores["selection_score"]
        for name, scores in new["selection_scores"].items()
    } == pytest.approx(
        {"v1 (k3)": 0.9021875, "v2 (k1)": 0.911525, "v3 (k2)": 0.947662}, abs=1e-6
    )
    assert new["overall_recommendation"]["experiment"] == "v3 (k2)"
    assert new["metrics"]["contextual_relevancy"]["experiments"]["v1 (k3)"] == {
        "average_score": 0.7444,
        "pass_rate": 55.0,
        "evaluated": 20,
        "passed": 11,
        "failed": 9,
        "unevaluated": 0,
    }
    assert new["missing_reports"] == []
    assert "did not score the retrieved text" in capsys.readouterr().out


def test_pass_rate_can_outweigh_a_higher_score(project):
    save_report(project, "v1", score=0.90, pass_rate=60.0)  # (0.90 + 0.60) / 2
    save_report(project, "v3", score=0.80, pass_rate=90.0)  # (0.80 + 0.90) / 2

    assert main(["compare", "v1", "v3"]) == 0

    best = compared(project)["overall_recommendation"]
    assert best["experiment"] == "v3 (k2)"
    assert best["selection_score"] == 0.85


def test_ties_go_to_the_smaller_k(project):
    for label in FOLDERS:
        save_report(project, label, score=0.9, pass_rate=90.0)

    main(["compare"])

    assert compared(project)["overall_recommendation"]["experiment"] == "v2 (k1)"


def test_a_version_missing_a_metric_cannot_win(project):
    nothing = {"average_score": None, "pass_rate": None}
    save_report(project, "v1", score=1.0, pass_rate=100.0, faithfulness=nothing)
    save_report(project, "v2", score=0.5, pass_rate=50.0)
    save_report(project, "v3", score=0.4, pass_rate=40.0)

    main(["compare"])

    assert compared(project)["overall_recommendation"]["experiment"] == "v2 (k1)"


def test_versions_without_a_report_are_named(project, capsys):
    save_report(project, "v1", score=0.9, pass_rate=90.0)
    save_report(project, "v2", score=0.8, pass_rate=80.0)

    assert main(["compare"]) == 0

    assert compared(project)["missing_reports"] == ["v3 (k2)"]
    assert "v3 (k2)" in capsys.readouterr().out


def test_one_report_is_not_a_comparison(project):
    save_report(project, "v1", score=0.9, pass_rate=90.0)

    assert main(["compare"]) == 1
    assert not (project / "reruns/experiment_comparison.json").exists()


def test_reports_on_different_test_sets_are_refused(project, capsys):
    save_report(project, "v1", score=0.9, pass_rate=90.0, cases=20)
    save_report(project, "v2", score=0.8, pass_rate=80.0, cases=35)

    assert main(["compare"]) == 1
    assert "20" in (err := capsys.readouterr().err) and "35" in err


def test_printed_pass_rates_match_the_report(project, capsys):
    save_report(project, "v1", score=0.9, pass_rate=95.0)
    save_report(project, "v2", score=0.8, pass_rate=80.0)

    main(["compare"])

    out = capsys.readouterr().out
    assert "95.00%" in out
    assert "9500" not in out
