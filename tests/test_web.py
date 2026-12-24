"""The results page's data, read from files like the ones evalx saves."""

import json
import threading
import urllib.error
import urllib.request

import pytest

import evalx_web
from evalx.config import METRICS, load_project


@pytest.fixture
def no_network():
    """Replaces the one in conftest: these tests talk to their own server."""


def rows(count, score=None, **changes):
    made = [
        {"question": f"Q{i}", "expected_answer": "E", "actual_answer": "A", "context": ["C"]}
        for i in range(count)
    ]
    if score is not None:
        made = [{**row, **dict.fromkeys(METRICS, score), **changes} for row in made]
    return made


@pytest.fixture
def project(tmp_path):
    (tmp_path / "evalx.toml").write_text(
        "[versions]\nv1 = { retriever_k = 3 }\nv2 = { retriever_k = 1 }\n", "utf-8"
    )
    return load_project(tmp_path)


def save(project, label, name, data, tail="", folder="reruns"):
    path = project.root / folder / project.versions[label].name / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in data) + tail, "utf-8")


def test_no_files_means_no_runs(project):
    assert evalx_web.load_runs(project) == []


def test_finished_run_has_the_winner(project):
    for label, score in (("v1", 0.8), ("v2", 0.9)):
        n = label[1]
        save(project, label, f"results{n}.jsonl", rows(3))
        save(project, label, f"evaluated_results{n}.jsonl", rows(3, score))

    [run] = evalx_web.load_runs(project)

    assert run["complete"] and run["trusted"]
    assert run["winner"] == "v2 (k1)"
    assert run["versions"][1]["selection"]["selection_score"] == 0.95


def test_unfinished_scoring_has_no_winner_and_skips_a_half_written_row(project):
    save(project, "v1", "results1.jsonl", rows(3))
    save(project, "v1", "evaluated_results1.jsonl", rows(3, 0.8))
    save(project, "v2", "results2.jsonl", rows(3))
    save(project, "v2", "evaluated_results2.partial.jsonl", rows(1, 0.9), tail='{"que')

    [run] = evalx_web.load_runs(project)

    assert [v["scored"] for v in run["versions"]] == [3, 1]
    assert run["winner"] is None
    assert run["questions"][1]["results"]["v2 (k1)"]["scores"] is None


def test_old_reports_are_marked_unreliable(project):
    save(project, "v1", "evaluated_results1.jsonl", rows(2, 1.0), folder="versions")

    [run] = evalx_web.load_runs(project)

    assert run["id"].endswith("-old") and not run["trusted"]


def test_checks_are_shown_before_there_are_answers(project):
    row = {
        "id": "Q1", "question": "Q", "role": None, "expected_behavior": "answer",
        "sources": ["A v1#1"], "missing_passages": [], "refused": None, "problem": None,
    }
    path = project.versions["v1"].checks_file
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"answers_checked": 0, "rows": [row]}), "utf-8")

    [run] = evalx_web.load_runs(project)

    assert run["winner"] is None and run["versions"][0]["answered"] == 0
    assert run["questions"][0]["results"]["v1 (k3)"]["check"]["sources"] == ["A v1#1"]


def test_a_leaking_version_cannot_win_on_the_page(project):
    stats = {"average_score": 1.0, "pass_rate": 100.0}
    checks = {
        "answers_checked": 1, "rows": [None], "exact_facts": stats,
        "leaks": {"count": 1, "total": 1}, "wrong_version": {"count": 0, "total": 1},
    }
    version = {
        "name": "v1 (k3)", "retriever_k": 3, "checks": {**checks, "rows": []},
        "answers": [{"question": "Q", "actual_answer": "A"}],
        "scored": [dict.fromkeys(evalx_web.METRICS, 1.0)],
    }

    run = evalx_web.build_run(
        "x", "X", [version, {**version, "name": "v2 (k1)"}],
        dataset="D", trusted=True, note="", safety=True,
    )

    assert run["winner"] is None and "leak" in run["versions"][0]["disqualified"]


def test_every_dataset_folder_is_found(tmp_path):
    for folder in ("penguin/first_20_questions", "penguin", "company_policy"):
        inner = tmp_path / "datasets" / folder
        inner.mkdir(parents=True, exist_ok=True)
        (inner / "evalx.toml").write_text("[versions]\nv1 = { retriever_k = 3 }\n", "utf-8")

    found = evalx_web.find_projects(tmp_path)
    assert [p.name for p in found] == ["company_policy", "penguin", "first_20_questions"]


def test_each_page_reads_only_its_own_system(tmp_path):
    rag, agent = tmp_path / "RAG Eval System", tmp_path / "AI Agent Eval System"
    for system, name in ((rag, "penguin"), (agent, "booking_agent")):
        folder = system / "datasets" / name
        folder.mkdir(parents=True)
        (folder / "evalx.toml").write_text("[versions]\nv1 = { retriever_k = 3 }\n", "utf-8")

    assert [p.name for p in evalx_web.find_projects(rag)] == ["penguin"]
    assert evalx_web.agent_datasets(agent) == ["booking_agent"]


def test_the_real_system_folders_are_connected():
    found = [p.root.name for p in evalx_web.find_projects(evalx_web.RAG_SYSTEM)]
    assert "penguin" in found
    assert evalx_web.AGENT_SYSTEM.is_dir()


def test_server_only_gives_the_page_and_the_results(project):
    (project.root / ".env").write_text("KEY=secret", "utf-8")
    server = evalx_web.make_server(project.root, project.root, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        assert b"EvalX" in urllib.request.urlopen(base + "/").read()
        assert json.load(urllib.request.urlopen(base + "/api/runs")) == {"runs": []}
        assert json.load(urllib.request.urlopen(base + "/api/agent")) == {"datasets": []}
        for path in ("/.env", "/../.env", "/evalx.toml"):
            with pytest.raises(urllib.error.HTTPError, match="404"):
                urllib.request.urlopen(base + path)
    finally:
        server.shutdown()
        server.server_close()
