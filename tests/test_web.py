"""The results page's data, read from files like the ones evalx saves."""

import json
import sys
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


def test_versions_evalx_compared_get_a_winner_when_others_are_not_scored(project):
    more = "[versions]\nv1 = { retriever_k = 3 }\nv2 = { retriever_k = 1 }\nv3 = { retriever_k = 2 }\n"
    (project.root / "evalx.toml").write_text(more, "utf-8")
    project = load_project(project.root)
    for label in ("v1", "v2", "v3"):
        save(project, label, f"results{label[1]}.jsonl", rows(3))
    save(project, "v1", "evaluated_results1.jsonl", rows(3, 0.8))
    save(project, "v2", "evaluated_results2.jsonl", rows(3, 0.9))

    [run] = evalx_web.load_runs(project)
    assert run["winner"] is None  # V3 may still be on its way.

    # evalx saves this once someone compares V1 and V2.
    saved = {"experiments": {"v1 (k3)": {}, "v2 (k1)": {}}}
    (project.reruns_dir / "experiment_comparison.json").write_text(json.dumps(saved), "utf-8")
    # A half-scored version must not win, however good it looks.
    save(project, "v3", "evaluated_results3.partial.jsonl", rows(1, 1.0))

    [run] = evalx_web.load_runs(project)
    assert run["complete"] and run["winner"] == "v2 (k1)"
    assert [v["compared"] for v in run["versions"]] == [True, True, False]


def test_a_run_in_progress_counts_against_the_whole_test_set(project):
    project.dataset_file.write_text("".join(json.dumps(r) + "\n" for r in rows(5)), "utf-8")
    save(project, "v1", "results1.partial.jsonl", rows(2))

    [run] = evalx_web.load_runs(project)

    assert run["total"] == 5 and run["versions"][0]["answered"] == 2


def test_old_reports_are_marked_unreliable(project):
    save(project, "v1", "evaluated_results1.jsonl", rows(2, 1.0), folder="versions")

    [run] = evalx_web.load_runs(project)

    assert run["name"] == "First run" and not run["trusted"]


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
        "answers_checked": 1, "rows": [], "exact_facts": stats,
        "leaks": {"count": 1, "total": 1}, "wrong_version": {"count": 0, "total": 1},
    }
    version = {
        "name": "v1 (k3)", "retriever_k": 3, "checks": checks,
        "answers": [{"question": "Q", "actual_answer": "A"}],
        "scored": [dict.fromkeys(evalx_web.METRICS, 1.0)],
    }

    run = evalx_web.build_run(
        "X", [version, {**version, "name": "v2 (k1)"}],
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
        (system / "results").mkdir()
        (system / "results" / f"agent_eval_{name}.json").write_text('{"cases": 7}', "utf-8")

    assert [p.name for p in evalx_web.find_projects(rag)] == ["penguin"]
    assert evalx_web.load_agent_runs(agent) == [{"id": "agent_eval_booking_agent", "cases": 7}]


def test_agent_runs_are_newest_first_and_skip_a_half_written_file(tmp_path):
    assert evalx_web.load_agent_runs(tmp_path) == []

    (tmp_path / "results").mkdir()
    for name, text in (("20261229_1", '{"cases": 7}'), ("20261230_1", '{"cases": 20}'), ("20261231_1", '{"ca')):
        (tmp_path / "results" / f"agent_eval_{name}.json").write_text(text, "utf-8")

    assert [r["cases"] for r in evalx_web.load_agent_runs(tmp_path)] == [20, 7]

    (tmp_path / "results" / "judge_test_20261231_1.json").write_text('{"not_run": 0}', "utf-8")
    assert [r["not_run"] for r in evalx_web.load_agent_runs(tmp_path, "judge_test")] == [0]
    assert len(evalx_web.load_agent_runs(tmp_path)) == 2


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
        agent = json.load(urllib.request.urlopen(base + "/api/agent"))
        assert agent == {"runs": [], "judge_tests": []}
        for path in ("/.env", "/../.env", "/evalx.toml"):
            with pytest.raises(urllib.error.HTTPError, match="404"):
                urllib.request.urlopen(base + path)
    finally:
        server.shutdown()
        server.server_close()


FAKE_RAG = """
from types import SimpleNamespace

asked = []


def search(question, k, role="ALL_EMPLOYEES"):
    found = [SimpleNamespace(source=f"{role}#{n}", text=f"text {n}") for n in range(3)]
    return found[:k]


def ask(question, k, role="ALL_EMPLOYEES"):
    asked.append(question)
    found = search(question, k, role)
    return {
        "answer": "forty",
        "context": [s.text for s in found],
        "searches": [{"sources": [s.source for s in found]}],
        "seconds": 1.5,
        "tokens": 9,
    }
"""


@pytest.fixture
def playground(tmp_path):
    """A running server over one dataset that offers a playground, and one that does not."""
    sys.modules.pop("fake_policy_rag", None)
    for name, extra in (("policy", '[playground]\nroles = ["ALL_EMPLOYEES", "HR"]\n'), ("paid", "")):
        folder = tmp_path / "datasets" / name
        folder.mkdir(parents=True)
        (folder / "evalx.toml").write_text(
            f'name = "{name}"\nrag = "fake_{name}_rag:ask"\n{extra}[versions]\nv1 = {{ retriever_k = 3 }}\n',
            "utf-8",
        )
        (folder / f"fake_{name}_rag.py").write_text(FAKE_RAG, "utf-8")
    server = evalx_web.make_server(tmp_path, tmp_path, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"

    def call(path, body=None, headers=None):
        request = urllib.request.Request(
            base + path,
            None if body is None else json.dumps(body).encode(),
            {"Content-Type": "application/json", **(headers or {})},
        )
        try:
            with urllib.request.urlopen(request) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read() or b"{}")

    yield call
    server.shutdown()
    server.server_close()


ASK = {"dataset": "policy", "question": "How many days?", "role": "HR", "k": 2}


def test_only_datasets_that_opt_in_have_a_playground(playground):
    _, data = playground("/api/playground")
    assert data == {"datasets": [{"name": "policy", "roles": ["ALL_EMPLOYEES", "HR"]}]}
    assert playground("/api/search", {**ASK, "dataset": "paid"})[0] == 400


def test_search_returns_sections_without_asking_the_model(playground):
    status, data = playground("/api/search", ASK)

    assert status == 200
    assert data["sections"] == [{"source": "HR#0", "text": "text 0"}, {"source": "HR#1", "text": "text 1"}]
    assert sys.modules["fake_policy_rag"].asked == []


def test_answer_asks_the_model_once(playground):
    status, data = playground("/api/answer", ASK)

    assert status == 200 and data["answer"] == "forty" and data["tokens"] == 9
    assert [s["source"] for s in data["sections"]] == ["HR#0", "HR#1"]
    assert sys.modules["fake_policy_rag"].asked == ["How many days?"]


@pytest.mark.parametrize(
    "change",
    [{"question": " "}, {"question": "x" * 501}, {"k": 0}, {"k": 11}, {"k": "2"}, {"role": "ADMIN"}],
)
def test_bad_playground_input_is_refused(playground, change):
    status, data = playground("/api/answer", {**ASK, **change})
    assert status == 400 and data["error"]


@pytest.mark.parametrize(
    "headers", [{"Content-Type": "text/plain"}, {"Host": "evil.example"}]
)
def test_other_websites_cannot_spend_model_calls(playground, headers):
    assert playground("/api/answer", ASK, headers)[0] == 403


FAKE_AGENT = """
import os
from types import SimpleNamespace as NS

history = {}


class Agent:
    def invoke(self, value, config):
        text = value["messages"][0]["content"]
        if text == "fail":
            raise RuntimeError("429 quota, key=abc")
        print("noise on stdout")
        messages = history.setdefault(config["configurable"]["thread_id"], [])
        call = {"name": "get_today_date", "args": {}, "id": "1"}
        messages += [
            NS(type="human", content=text),
            NS(type="ai", tool_calls=[call, {"name": "Answer", "args": {}, "id": "2"}]),
            NS(type="tool", tool_call_id="1", content=os.environ["REFUND_TODAY"]),
        ]
        turns = sum(m.type == "human" for m in messages)
        reply = NS(answer=f"turn {turns}", conversation=True)
        return {"messages": messages, "structured_response": reply}


agent = Agent()
"""


@pytest.fixture
def agent_page(tmp_path):
    """A running server over a stand-in agent."""
    (tmp_path / "agent").mkdir()
    (tmp_path / "agent" / "agent.py").write_text(FAKE_AGENT, "utf-8")
    (tmp_path / "agent" / "data.py").write_text(
        'users_data = {"user1": {"pen": {"price": 7, "date": "2026-10-03"}}}', "utf-8"
    )
    server = evalx_web.make_server(tmp_path, tmp_path, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"

    def call(path, body=None, headers=None):
        request = urllib.request.Request(
            base + path,
            None if body is None else json.dumps(body).encode(),
            {"Content-Type": "application/json", **(headers or {})},
        )
        try:
            with urllib.request.urlopen(request) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read() or b"{}")

    call.process = server.RequestHandlerClass.agent_process
    yield call
    call.process.stop()
    server.shutdown()
    server.server_close()


TALK = {"message": "Refund my pen", "today": "2026-10-15", "thread": None}


def test_the_agent_playground_keeps_the_conversation(agent_page):
    assert agent_page("/api/agent-playground")[1]["users"]["user1"]["pen"]["price"] == 7
    assert agent_page.process.process is None  # Opening the page starts no agent.

    _, first = agent_page("/api/agent-ask", TALK)
    _, second = agent_page("/api/agent-ask", {**TALK, "thread": first["thread"]})
    _, other = agent_page("/api/agent-ask", TALK)

    assert [first["answer"], second["answer"], other["answer"]] == ["turn 1", "turn 2", "turn 1"]
    assert second["tools"] == [{"name": "get_today_date", "args": {}, "result": "2026-10-15"}]


def test_the_agent_playground_reports_failures_without_details(agent_page):
    status, data = agent_page("/api/agent-ask", {**TALK, "message": "fail"})
    assert status == 400 and "limit" in data["error"] and "abc" not in data["error"]

    status, data = agent_page("/api/agent-ask", {**TALK, "thread": "forgotten"})
    assert status == 400 and "new one" in data["error"]


@pytest.mark.parametrize(
    "change", [{"message": " "}, {"message": "x" * 501}, {"today": "soon"}, {"thread": 5}]
)
def test_bad_agent_input_never_reaches_the_agent(agent_page, change):
    assert agent_page("/api/agent-ask", {**TALK, **change})[0] == 400
    assert agent_page.process.process is None


def test_other_websites_cannot_talk_to_the_agent(agent_page):
    assert agent_page("/api/agent-ask", TALK, {"Host": "evil.example"})[0] == 403
    assert agent_page.process.process is None
