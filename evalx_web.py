"""Show EvalX results in the browser. Run: uv run python evalx_web.py

It only reads the files evalx saves. It never calls an AI service, changes a
result or starts a run, so it is safe to leave open while evalx is scoring.
"""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from evalx.compare import build_comparison, disqualification
from evalx.config import CONFIG_NAME, METRICS, THRESHOLD, load_project
from evalx.report import metric_statistics
from evalx.storage import partial_file

ROOT = Path(__file__).resolve().parent
PAGE = ROOT / "web" / "index.html"

# Each evaluation page reads only its own system's folder.
RAG_SYSTEM = ROOT / "RAG Eval System"
AGENT_SYSTEM = ROOT / "AI Agent Eval System"


def read_saved_rows(path):
    """Read a JSONL file that evalx may still be writing to."""
    if not path.exists():
        return []

    rows = []
    for line in path.read_text("utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            break  # The last row is only half written.
    return rows


def finished_or_partial(path):
    return read_saved_rows(path) or read_saved_rows(partial_file(path))


def build_run(run_id, name, versions, *, dataset, trusted, note, safety=False):
    """Describe one run. versions: [{name, retriever_k, answers, scored, checks}]."""
    started = [v for v in versions if v["answers"]]
    total = max((len(v["answers"]) for v in started), default=0)
    complete = len(started) > 1 and all(
        len(v["answers"]) == len(v["scored"]) == total for v in started
    )

    reports = {
        v["name"]: {
            "retriever_k": v["retriever_k"],
            "number_of_test_cases": len(v["scored"]),
            "results": {m: metric_statistics(v["scored"], m) for m in METRICS},
        }
        for v in versions
    }
    checked = {v["name"]: v.get("checks") for v in versions} if safety else None
    comparison = build_comparison(reports, [], checked)

    questions = {}

    def result_for(row, version):
        """This question's entry for the version. One question can have two ids."""
        key = row.get("id") or row["question"]
        entry = questions.setdefault(
            key,
            {
                "id": row.get("id"),
                "question": row["question"],
                "role": row.get("role"),
                "expected": None,
                "results": {},
            },
        )
        entry["expected"] = entry["expected"] or row.get("expected_answer")
        return entry["results"].setdefault(
            version["name"],
            {"answer": None, "context": None, "scores": None, "check": None},
        )

    for version in versions:
        for row in (version.get("checks") or {}).get("rows", []):
            result_for(row, version)["check"] = {
                key: row[key]
                for key in ("expected_behavior", "sources", "missing_passages", "refused", "problem")
            }
        for index, answer in enumerate(version["answers"]):
            scored = version["scored"][index] if index < len(version["scored"]) else None
            result_for(answer, version).update(
                answer=answer.get("actual_answer"),
                context=answer.get("context"),
                scores={m: scored.get(m) for m in METRICS} if scored else None,
            )

    return {
        "id": run_id,
        "name": name,
        "dataset": dataset,
        "trusted": trusted,
        "note": note,
        "complete": complete,
        "threshold": THRESHOLD,
        "rule": (comparison["overall_recommendation"] or {}).get("selection_method"),
        # True when unsafe versions are removed before the winner is picked.
        "safety": safety,
        "metrics": METRICS,
        "versions": [
            {
                "name": v["name"],
                "retriever_k": v["retriever_k"],
                "answered": len(v["answers"]),
                "scored": len(v["scored"]),
                "metrics": reports[v["name"]]["results"],
                "selection": comparison["selection_scores"].get(v["name"]),
                "disqualified": disqualification(v.get("checks")) if safety else None,
                "checks": {k: c for k, c in v["checks"].items() if k != "rows"}
                if v.get("checks")
                else None,
            }
            for v in versions
        ],
        # Half-scored versions cannot be ranked fairly.
        "winner": (comparison["overall_recommendation"] or {}).get("experiment")
        if complete
        else None,
        "questions": list(questions.values()),
    }


def saved_versions(project, folder):
    found = []
    for version in project.versions.values():
        here = folder / version.name
        answers = finished_or_partial(here / version.results_file.name)
        scored = finished_or_partial(here / version.evaluated_file.name)
        checks = here / version.checks_file.name
        if answers or scored or checks.exists():
            found.append(
                {
                    "name": version.name,
                    "retriever_k": version.retriever_k,
                    "answers": answers or scored,
                    "scored": scored,
                    "checks": json.loads(checks.read_text("utf-8"))
                    if checks.exists()
                    else None,
                }
            )
    return found


def find_projects(rag_system):
    """Every folder in datasets/ with its own settings, however deep."""
    return [load_project(p.parent) for p in sorted(rag_system.glob(f"datasets/**/{CONFIG_NAME}"))]


def load_runs(project):
    runs = []
    prefix = project.root.name

    if current := saved_versions(project, project.reruns_dir):
        runs.append(
            build_run(
                f"{prefix}-current",
                "Current run",
                current,
                dataset=project.name,
                trusted=True,
                safety=project.labels_file.exists(),
                note="Checked on the text EvalX really retrieved.",
            )
        )
    if old := saved_versions(project, project.old_reports_dir):
        runs.append(
            build_run(
                f"{prefix}-old",
                "First run",
                old,
                dataset=project.name,
                trusted=False,
                note="These scores judged text the model wrote about its sources, "
                "not the text it retrieved. Do not rely on them.",
            )
        )
    return runs


def agent_datasets(agent_system):
    """Folder names only: EvalX cannot score agents yet."""
    return sorted(p.name for p in agent_system.glob("datasets/*") if p.is_dir())


class Handler(BaseHTTPRequestHandler):
    rag_system = agent_system = None

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            self.reply(200, "text/html; charset=utf-8", PAGE.read_bytes())
        elif path == "/api/runs":
            runs = [r for p in find_projects(self.rag_system) for r in load_runs(p)]
            self.reply_json({"runs": runs})
        elif path == "/api/agent":
            self.reply_json({"datasets": agent_datasets(self.agent_system)})
        else:
            self.reply(404, "text/plain; charset=utf-8", b"Not found")

    def reply_json(self, data):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.reply(200, "application/json; charset=utf-8", body)

    def reply(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def make_server(rag_system, agent_system, port):
    # 127.0.0.1 keeps the page on this computer only.
    handler = type(
        "ProjectHandler",
        (Handler,),
        {"rag_system": rag_system, "agent_system": agent_system},
    )
    return ThreadingHTTPServer(("127.0.0.1", port), handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    for folder in (RAG_SYSTEM, AGENT_SYSTEM):
        if not folder.is_dir():
            parser.error(f"{folder} is missing. Was it moved or renamed?")

    server = make_server(RAG_SYSTEM, AGENT_SYSTEM, args.port)
    print(f"EvalX is at http://localhost:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
