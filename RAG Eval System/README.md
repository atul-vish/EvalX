# RAG Eval System
EvalX is an intelligent evaluation framework designed to assess, benchmark, and optimize Retrieval-Augmented Generation (RAG) systems. It provides systematic insights into retrieval accuracy, contextual relevance, answer faithfulness, and hallucination detection through comprehensive evaluation metrics and automated testing.

## Folders

Paths here start in this folder, `RAG Eval System`. Each dataset has its own folder, with its documents, questions, RAG, settings
and results:

```
datasets/
  penguin/                 the penguin PDF
    pdfs/                  the document
    eval_dataset.jsonl     24 harder questions (all 44 are in eval_dataset_44.jsonl)
    evalx.toml             versions and judge
    RAG_1/                 the RAG that answers them
    reruns/                new results (made by evalx)
    first_20_questions/    record of the first 20-question run
    versions/              older results, kept for reference
  company_policy/          the Meridian Axis policies
    policies/              the documents
    eval_dataset.jsonl     31 questions
    eval_labels.jsonl      facts a good answer states
    evalx.toml             versions and judge
    company_rag.py         the RAG that answers them
    reruns/                results
src/evalx/                 the evalx command, shared by every dataset
tests/                     tests for the command and the datasets
delete/                    unused files set aside; its README says how to restore them
```

Run `evalx` from inside a dataset's folder. To add a dataset, make a folder in
`datasets/` with its own `evalx.toml` and `eval_dataset.jsonl`.

## Use

With [uv](https://docs.astral.sh/uv/) installed, from the main EvalX folder:

```
uv sync
cd "RAG Eval System/datasets/penguin"
uv run evalx all
```

`evalx all` does four steps for every version, skips what is already done, and
asks before it calls a model. Each step can also be run alone:

| Command | What it does | Calls a model? |
|---------|--------------|-------|
| `evalx run` | asks the RAG every question in `eval_dataset.jsonl` | yes |
| `evalx score` | scores the answers with DeepEval | yes |
| `evalx save` | writes each version's JSON report | no |
| `evalx compare` | compares the reports and recommends a version | no |

Add version names to limit a command, such as `uv run evalx score v2`.
`--yes` skips the question about paid calls.

Both the answers and the scores use Gemini, within its free limits. They need
`GOOGLE_API_KEY=your-key` in a file named `.env` in this folder, `RAG Eval System`.
`GEMINI_API_KEY` works too. No other key is used, not even one in the main EvalX folder,
a dataset's folder or the terminal. Do not commit that file. For the penguins, the answer model is set in
`RAG_1/agent.py`, the search model in `RAG_1/indexing.py` and the judge in
`evalx.toml`.

The penguin `eval_dataset.jsonl` has the 24 harder of 44 questions (to restore all 44, see `datasets/penguin/RERUN.md`),
each with a `type`: `two_passages`, `three_passages`, `similar_facts`
or `not_covered`. The first run, with 20 questions and answers by GPT-4o, is
kept in `datasets/penguin/first_20_questions/`. Run `uv run evalx compare` there to see it again.
Do not compare its scores with new ones: the questions and the models differ.

## Try another configuration

Versions are set in each dataset's `evalx.toml`. Add a line and run `uv run evalx all` again:

```toml
v4 = { retriever_k = 5 }
```

## Test

`uv run pytest`, from the main EvalX folder, uses stand-ins for the models, so it needs no key and costs nothing.

## Company policies

This dataset, its tests and the `delete/` folder are not on GitHub.

`datasets/company_policy/` is a second test set: 28 questions (31 runs) over the
Meridian Axis policies, answered by `company_rag.py`. From the main EvalX folder:

```
cd "RAG Eval System/datasets/company_policy"
uv run evalx check   # free: does the search find the right sections?
uv run evalx all     # answers and scores with Gemini, within its free limits
```

The questions about confidential policies are asked twice: by someone who may
not read them, who must be refused, and by someone who may. Both the answers and
the scores need `GOOGLE_API_KEY` in the `.env` of the `RAG Eval System` folder.

`evalx check` also counts leaks and wrong policy versions, the share of exact
facts, search recall, precision and rank, and time and tokens per answer. Edit
the facts in `eval_labels.jsonl`; saved answers stay usable. A company
version with a leak, a wrong version or unchecked answers cannot win, and
context relevancy does not count towards the winner.

## See the results

The results page is shared by both systems. See the README of the main EvalX folder.
