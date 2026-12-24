"""Reads evalx.toml, the one place that says which K each version uses."""

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

CONFIG_NAME = "evalx.toml"

# A score at or above this passes.
THRESHOLD = 0.7

METRICS = {
    "answer_relevancy": "Answer Relevancy",
    "faithfulness": "Faithfulness",
    "contextual_relevancy": "Contextual Relevancy",
    "correctness": "Correctness",
}


class EvalxError(Exception):
    """A problem the person can fix. The command prints it without a traceback."""


@dataclass(frozen=True)
class Version:
    label: str
    retriever_k: int
    reruns_dir: Path
    # None uses DeepEval's default OpenAI judge.
    judge_model: str | None = None

    @property
    def judge(self):
        """The name saved with each score, so judges are never mixed."""
        return self.judge_model or "openai-default"

    @property
    def name(self):
        return f"{self.label} (k{self.retriever_k})"

    @property
    def experiment_name(self):
        return f"experiment_{self.label}_k{self.retriever_k}"

    @property
    def _suffix(self):
        """v1 is saved as results1.jsonl; other labels are used whole."""
        return re.sub(r"^v(?=\d+$)", "", self.label)

    @property
    def results_file(self):
        return self.reruns_dir / self.name / f"results{self._suffix}.jsonl"

    @property
    def evaluated_file(self):
        return self.reruns_dir / self.name / f"evaluated_results{self._suffix}.jsonl"

    @property
    def checks_file(self):
        return self.reruns_dir / self.name / f"checks{self._suffix}.json"

    def report_file(self, reports_dir=None):
        folder = reports_dir or self.reruns_dir
        return folder / self.name / f"experiment_{self.label}.jsonl"


@dataclass(frozen=True)
class Project:
    root: Path
    versions: dict[str, Version]
    # The function that answers a question, as module:function.
    rag: str = "RAG_1.agent:ask"
    # What the results page calls this dataset.
    name: str = "EvalX"

    @property
    def dataset_file(self):
        return self.root / "eval_dataset.jsonl"

    @property
    def labels_file(self):
        return self.root / "eval_labels.jsonl"

    @property
    def reruns_dir(self):
        """Reports that score the chunks the RAG really retrieved."""
        return self.root / "reruns"

    @property
    def old_reports_dir(self):
        """Reports from before 2026-12-23, which scored model-written context."""
        return self.root / "versions"

    def choose(self, labels):
        """Return the named versions, or all of them when none are named."""
        unknown = [label for label in labels if label not in self.versions]
        if unknown:
            raise EvalxError(
                f"Unknown version: {', '.join(unknown)}. "
                f"{CONFIG_NAME} has {', '.join(self.versions)}."
            )
        return [self.versions[label] for label in dict.fromkeys(labels or self.versions)]


def load_project(start=None):
    """Find evalx.toml in this folder or a parent, and read it."""
    start = Path(start or Path.cwd()).resolve()

    for root in (start, *start.parents):
        if (root / CONFIG_NAME).is_file():
            break
    else:
        raise EvalxError(
            f"No {CONFIG_NAME} in {start} or above it. "
            "Run this from a dataset folder, such as RAG Eval System/datasets/penguin."
        )

    try:
        settings = tomllib.loads((root / CONFIG_NAME).read_text("utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise EvalxError(f"{CONFIG_NAME} is not valid TOML: {error}") from error

    rag = settings.get("rag", Project.rag)
    if not isinstance(rag, str) or not re.fullmatch(r"[\w.]+:\w+", rag):
        raise EvalxError(
            f'{CONFIG_NAME}: rag needs the form "module:function", such as "{Project.rag}".'
        )

    table = settings.get("versions")
    if not isinstance(table, dict) or not table:
        raise EvalxError(f"{CONFIG_NAME} needs a [versions] section.")

    judge = settings.get("judge", {})
    judge_model = judge.get("model") if isinstance(judge, dict) else None
    if "judge" in settings and not (
        isinstance(judge_model, str) and judge_model.startswith("gemini-")
    ):
        raise EvalxError(
            f"{CONFIG_NAME}: [judge] needs model set to a Gemini model, such as "
            '"gemini-3.5-flash-lite". Remove [judge] to use OpenAI.'
        )

    versions = {}

    for label, values in table.items():
        # The label becomes part of folder and file names.
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", label):
            raise EvalxError(
                f"{CONFIG_NAME}: version name {label!r} may only use letters, "
                "digits, - and _."
            )

        k = values.get("retriever_k") if isinstance(values, dict) else None
        if type(k) is not int or k < 1:
            raise EvalxError(
                f"{CONFIG_NAME}: {label} needs retriever_k set to a whole "
                "number of 1 or more."
            )

        versions[label] = Version(label, k, root / "reruns", judge_model)

    return Project(root, versions, rag, str(settings.get("name", root.name)))
