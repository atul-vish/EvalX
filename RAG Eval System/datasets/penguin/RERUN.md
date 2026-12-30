# Re-running V1, V2 and V3

The reports in `versions/` scored text the model wrote about its sources, not
the text EvalX retrieved. They are kept for reference, but the V3 win they show
is not reliable. `uv run evalx compare --old` still shows them.

To make new reports, run this from `RAG Eval System/datasets/penguin`:

```
uv sync
uv run evalx all
```

It says how many model calls are left and asks before making them. A full run of
all three versions is about 940 Gemini calls: 144 for the answers and 792
for the scores, plus a few embedding calls. At about 500 free calls a day that
takes about 2 days. The company policies in `RAG Eval System/datasets/company_policy/` use the same daily limit.

Every answer and score is saved as it is made. If the run stops, for example
because the daily limit is used up, run the same command again the next day and
it carries on. Use the same DeepEval judge model throughout, or the scores cannot be
compared.

## Reading the results

- New files go in `reruns/`. The comparison is `reruns/experiment_comparison.json`.
- `context` in each results file is the list of chunks the model was shown.
- The model may search more than once for a question. It then sees more than K
  chunks, and all of them are scored. `searches` lists each search.
- If the model answers without searching, faithfulness and contextual relevancy
  are left empty for that question and counted as `unevaluated`.
- The test set has 24 questions (to restore all 44, set aside `eval_dataset.jsonl` and `reruns/`, then rename `eval_dataset_44.jsonl` and `reruns_44_questions/` to those names) and the PDF has only 10 chunks, so treat small
  differences between versions as noise.
- If you change `eval_dataset.jsonl`, `evalx` refuses to mix the old answers
  with the new questions. Rename `reruns/` to start again.

## Old scripts

`eval_runner.py`, `eval_all_metrics.py`, `save_experiment.py` and
`compare_experiments.py` now just call `evalx`. The scripts of the
old runs are in the `delete/` folder of `RAG Eval System`. Do not use them for new ones.
