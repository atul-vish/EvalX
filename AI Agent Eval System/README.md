# AI Agent Eval System

Runs a refund support agent on fixed cases, then checks and scores what it did: the tools it called, the refund ticket it issued and the answer it gave.

Based on [LangChain_Agent_Evaluation_System](https://github.com/Mohamad-Hachem/LangChain_Agent_Evaluation_System) by Mohamad Hachem.

- [How it works](docs/ARCHITECTURE.md)

## Refunds are recorded

The agent refunds a purchase once and writes it to `refunds.db` in this folder (`REFUND_LEDGER` moves it). Deleting that file makes every purchase refundable again. The evaluation and the web playground are practice runs: they neither read nor write it.

## Folders

```
agent/                  the refund agent: model, prompt, tools, sample purchases
evaluations/
  eval_all.py           runs the agent, checks it, scores it and saves the result
  checks.py             free checks: was the right ticket issued?
  dataset.py            the 24 cases, which are risky, and the date they are true on
  model.py              the judge
  judge_test.py         gives the judge wrong answers, to see whether it notices
  tool_correctness.py   and six more: the same run with one metric
tests/                  tests with stand-in models
results/                saved results (made by eval_all.py, not in Git)
```

## Run

Needs `GOOGLE_API_KEY=your-key` in the `.env` of this folder. `GEMINI_API_KEY` works too. No other key is used, not even one in the main EvalX folder or set in the terminal. From this folder:

```
uv run python evaluations/eval_all.py                              all 7 metrics, about 450 model calls
uv run python evaluations/eval_all.py --checks-only                agent and free checks, about 140 calls
uv run python evaluations/eval_all.py --checks-only --risky --repeat 3   each risky case 3 times, all must pass, about 270 calls
uv run python evaluations/judge_test.py                           test the judge, about 20 calls
uv run python evaluations/eval_all.py --checks-only --cases 8 12   only those cases
uv run python evaluations/eval_all.py --metrics tool_correctness   only the metrics you name
```

It asks before it calls a model; `--yes` skips the question. The result is printed and saved in `results/`. The command returns 1 if a refund check failed or a score is missing. A low score alone does not make it return 1.

To talk to the agent yourself: `uv run python agent/agent.py`. It uses today's date, so the sample purchases of 2026 may all be too old to refund.

## Models

| | Default | Change it with |
|---|---|---|
| Agent | `google_genai:gemini-3.5-flash-lite` | `AGENT_MODEL`, such as `openai:gpt-6-luna` |
| Judge | `gemini-3.5-flash-lite` | `JUDGE_MODEL`, such as `gpt-6-luna` |

With a key from a different Google project than the RAG evaluation's, this has its own free limit. OpenAI models need `OPENAI_API_KEY` in the same `.env`.

## What is measured

| | Question | Needs a judge | Passes at |
|---|---|---|---|
| Refund checks | Was exactly the right ticket issued, and the amount stated? | No | no problems |
| Task completion | Did the agent do what was asked, under the rules? | Yes | 0.8 |
| Step efficiency | Were there needless steps? | Yes | 0.8 |
| Plan quality | Was the plan good? | Yes | 0.8 |
| Plan adherence | Did it follow its plan? | Yes | 0.8 |
| Argument correctness | Were the tool inputs right for the request? | Yes | 0.8 |
| Tool correctness | Were the expected tools called, with the expected inputs? | No | 0.9 |
| Answer correctness | Does the answer agree with the expected one? | Yes | 0.8 |

Read these with care:

- **Tool correctness ignores extra tools.** An agent that issues a forbidden refund can still score 1.0. The refund checks catch that.
- **The plan metrics mean little for this agent**, because it writes no plan. DeepEval gives 1.0 when it finds none, so those cases are left out and counted under "No plan".

## The fixed date

The purchases have fixed dates, so the expected answers hold on one day only: `REFERENCE_DATE` in `evaluations/dataset.py`, 2026-10-15. The evaluation gives the agent that date. If you change the purchases or the cases, the tests tell you when an expected ticket no longer fits the rules.

## Test

From the main EvalX folder: `uv run pytest "AI Agent Eval System/tests"`. It needs no key and costs nothing.
