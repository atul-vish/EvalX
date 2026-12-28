"""Show EvalX results in the browser. Run: uv run python evalx_web.py

It reads the files evalx saves and never changes a result or starts a run.
Only one thing calls an AI service: the playground's "Get answer" button, for a
dataset whose evalx.toml has a [playground] section.
"""

import argparse
import json
import threading
import tomllib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from dotenv import load_dotenv

from evalx.answers import load_rag
from evalx.compare import build_comparison
from evalx.config import CONFIG_NAME, METRICS, THRESHOLD, EvalxError, load_project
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


def build_run(name, versions, *, dataset, trusted, note, safety=False, asked=0, compared=()):
    """Describe one run. versions: [{name, retriever_k, answers, scored, checks}].

    asked is the size of the test set. compared names the versions evalx has
    already compared; without it, every started version must be scored.
    """
    ranked = [v for v in versions if (v["name"] in compared if compared else v["answers"])]
    total = max([asked, *(len(v["answers"]) for v in versions)])
    complete = len(ranked) > 1 and all(
        len(v["answers"]) == len(v["scored"]) == total for v in ranked
    )

    reports = {
        v["name"]: {
            "retriever_k": v["retriever_k"],
            "number_of_test_cases": len(v["scored"]),
            "results": {m: metric_statistics(v["scored"], m) for m in METRICS},
        }
        for v in versions
    }
    checked = {v["name"]: v.get("checks") for v in ranked} if safety else None
    comparison = build_comparison({v["name"]: reports[v["name"]] for v in ranked}, [], checked)

    questions = {}

    def result_for(row, version):
        """This question's entry for the version. One question can have two ids."""
        key = row.get("id") or row["question"]
        entry = questions.setdefault(
            key,
            {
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
        "name": name,
        "dataset": dataset,
        "trusted": trusted,
        "note": note,
        "complete": complete,
        "total": total,
        "threshold": THRESHOLD,
        # True when unsafe versions are removed before the winner is picked.
        "safety": safety,
        "metrics": METRICS,
        "versions": [
            {
                "name": v["name"],
                "retriever_k": v["retriever_k"],
                "answered": len(v["answers"]),
                "scored": len(v["scored"]),
                "compared": v in ranked,
                "metrics": reports[v["name"]]["results"],
                "selection": comparison["selection_scores"].get(v["name"]),
                "disqualified": comparison["disqualified"].get(v["name"]),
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


def compared_versions(project):
    """The versions in evalx's own saved comparison, if it has made one."""
    path = project.reruns_dir / "experiment_comparison.json"
    try:
        return list(json.loads(path.read_text("utf-8"))["experiments"])
    except (FileNotFoundError, json.JSONDecodeError):
        return []  # Not made yet, or being written right now.


def load_runs(project):
    runs = []

    if current := saved_versions(project, project.reruns_dir):
        runs.append(
            build_run(
                "Current run",
                current,
                dataset=project.name,
                trusted=True,
                safety=project.labels_file.exists(),
                asked=len(read_saved_rows(project.dataset_file)),
                compared=compared_versions(project),
                note="Checked on the text EvalX really retrieved.",
            )
        )
    if old := saved_versions(project, project.old_reports_dir):
        runs.append(
            build_run(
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


MAX_QUESTION = 500
MAX_K = 10

# One question to the model at a time, so its pacing for the free limit holds.
ASKING = threading.Lock()


def playgrounds(rag_system):
    """Datasets that opted in, by name: (project, roles).

    Opting in matters: importing some RAGs already pays to index their documents.
    """
    found = {}
    for project in find_projects(rag_system):
        settings = tomllib.loads((project.root / CONFIG_NAME).read_text("utf-8"))
        if "playground" in settings:
            found[project.name] = project, settings["playground"].get("roles", [])
    return found


def play(rag_system, request, answer):
    """Search for one question and, if answer is true, also ask the model."""
    offered = playgrounds(rag_system)
    if request.get("dataset") not in offered:
        raise EvalxError("That dataset has no playground.")
    project, roles = offered[request["dataset"]]

    question = request.get("question")
    if not isinstance(question, str) or not question.strip() or len(question) > MAX_QUESTION:
        raise EvalxError(f"Type a question of at most {MAX_QUESTION} characters.")
    k = request.get("k")
    if type(k) is not int or not 1 <= k <= MAX_K:
        raise EvalxError(f"K must be a whole number from 1 to {MAX_K}.")
    options = {}
    if roles:
        if request.get("role") not in roles:
            raise EvalxError("Choose one of the listed roles.")
        options["role"] = request["role"]

    rag = load_rag(project)
    if not answer:
        found = rag.search(question.strip(), k, **options)
        return {"sections": [{"source": s.source, "text": s.text} for s in found]}

    with ASKING:
        result = getattr(rag, project.rag.split(":")[1])(question.strip(), k=k, **options)
    sources = [s for search in result["searches"] for s in search["sources"]]
    return {
        "answer": result["answer"],
        "sections": [{"source": s, "text": t} for s, t in zip(sources, result["context"])],
        "seconds": result.get("seconds"),
        "tokens": result.get("tokens"),
    }


class Handler(BaseHTTPRequestHandler):
    rag_system = agent_system = None

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            self.reply(200, "text/html; charset=utf-8", PAGE.read_bytes())
        elif path == "/api/runs":
            runs = [r for p in find_projects(self.rag_system) for r in load_runs(p)]
            self.reply_json({"runs": runs})
        elif path == "/api/playground":
            offered = playgrounds(self.rag_system)
            self.reply_json(
                {"datasets": [{"name": n, "roles": r} for n, (_, r) in offered.items()]}
            )
        elif path == "/api/agent":
            self.reply_json({"datasets": agent_datasets(self.agent_system)})
        else:
            self.reply(404, "text/plain; charset=utf-8", b"Not found")

    def do_POST(self):
        if self.path not in ("/api/search", "/api/answer"):
            return self.reply(404, "text/plain; charset=utf-8", b"Not found")
        # Another website open in the browser must not be able to use this: it
        # cannot send JSON here without permission, and cannot fake the Host.
        host = self.headers.get("Host", "").rsplit(":", 1)[0]
        if host not in ("localhost", "127.0.0.1") or (
            self.headers.get_content_type() != "application/json"
        ):
            return self.reply_json({"error": "Not allowed."}, 403)

        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 4096:
                raise ValueError
            request = json.loads(self.rfile.read(length))
            if not isinstance(request, dict):
                raise ValueError
        except ValueError:
            return self.reply_json({"error": "The request could not be read."}, 400)

        try:
            data = play(self.rag_system, request, self.path == "/api/answer")
        except EvalxError as error:
            return self.reply_json({"error": str(error)}, 400)
        except Exception as error:  # A RAG can fail in its own ways; say which.
            print(f"Playground: {type(error).__name__}: {error}", flush=True)
            return self.reply_json(
                {"error": "The RAG failed. The terminal running EvalX shows why."}, 500
            )
        self.reply_json(data)

    def reply_json(self, data, status=200):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.reply(status, "application/json; charset=utf-8", body)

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
    load_dotenv(ROOT / ".env")  # The key for "Get answer".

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
