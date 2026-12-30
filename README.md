# EvalX
EvalX measures how well RAG applications answer, compares their configurations and recommends the best one. Evaluation of AI agents is planned.

```
RAG Eval System/        everything for RAG evaluation: datasets, code, tests, results
AI Agent Eval System/   everything for agent evaluation (planned, no code yet)
web/  evalx_web.py      the results page, shared by both
tests/                  tests for the results page
pyproject.toml          the Python setup, shared by both
```

How to run a RAG evaluation is in [RAG Eval System/README.md](RAG%20Eval%20System/README.md).

## See the results

From this folder:

```
uv run python evalx_web.py
```

Then open http://localhost:8000. RAG evaluation reads `RAG Eval System`, and
Agent evaluation reads `AI Agent Eval System`. The page reads saved files. Its playground, for a dataset whose
`evalx.toml` has a `[playground]` section, also searches the documents for free,
and makes one Gemini call each time you choose "Get answer".

## Test

`uv run pytest`, from this folder, uses stand-ins for the models, so it needs no key and costs nothing.

## Keys

RAG evaluation and the RAG playground use only the Google key in `RAG Eval System/.env`.
A `.env` in this folder is not used. Git ignores both.
