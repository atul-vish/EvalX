# AI Agent Eval System: Architecture

As of 29 December 2026.

## Overview

```mermaid
flowchart TD
    D["dataset.py<br/>24 cases, reference date"] --> R["eval_all.py"]
    R -->|"one question"| A["Refund agent<br/>LangChain + Gemini"]
    A <--> T["tools.py<br/>history, date, amount, ticket"]
    T --> P["data.py<br/>sample purchases"]
    A -->|"answer, tool calls"| C["checks.py<br/>right ticket? no judge"]
    A -->|"trace"| M1["Task completion, step efficiency<br/>plan quality, plan adherence"]
    A -->|"answer, tool calls"| M2["Argument, tool and<br/>answer correctness"]
    J["model.py<br/>Gemini judge"] --> M1
    J --> M2
    C --> S["results/agent_eval_DATE.json"]
    M1 --> S
    M2 --> S
```

## Parts

| File | Job |
|---|---|
| `agent/env.py` | Loads the key from this folder's `.env`, and from nowhere else |
| `agent/models.py` | Builds the agent's model, kept to the free request rate |
| `agent/prompts.py` | The refund policy in words |
| `agent/tools.py` | The four tools, and `check_refund`, the refund policy in code |
| `agent/data.py` | Ten sample customers |
| `agent/objects.py` | The shape of an answer: the text, and whether the conversation goes on |
| `agent/agent.py` | Joins these into the agent, and a chat in the terminal |
| `evaluations/dataset.py` | Each case: message, expected answer, expected tool calls. Also `REFERENCE_DATE` |
| `evaluations/checks.py` | Compares issued tickets with the expected one |
| `evaluations/model.py` | Chooses the judge. Uses EvalX's paced Gemini judge |
| `evaluations/judge_test.py` | Tests the judge with answers that are wrong on purpose |
| `evaluations/eval_all.py` | The runner: ask, check, score, save, print |
| `evaluations/<metric>.py` | Calls the runner with one metric |

## What happens in a run

1. The runner says how many model calls it will make and waits for a yes.
2. It sets `REFUND_TODAY` to the reference date, which the agent's date tool and refund rules read.
3. For each case it starts a new conversation and sends its messages in order, usually just one. The whole conversation is one trace. A failure is recorded and the run goes on.
4. The four trace metrics score that case as soon as the agent answers. DeepEval's `CallbackHandler` records the trace they read.
5. After the last case, the other three metrics score the same saved answers. The agent is not asked again.
6. The result is saved, also after Ctrl+C. The scores are printed.

## Decisions

| Decision | Why |
|---|---|
| Refund rules live in code, not only in the prompt | A model can be wrong or tricked. The ticket tool refuses whatever the rules refuse |
| The ticket tool takes items, not an amount | The model never decides how much money is paid |
| A purchase is refunded once, recorded in `refunds.db` | The record outlives the conversation and a restart. A ticket with one repeated item is refused whole |
| The evaluation and playground set `practice` | Trying the agent must not use up real refunds. Only code can set it, never the model |
| A refused ticket request still fails the check | The tool stopped it, but the agent should not have tried |
| Refund checks use no judge | The most important question needs an exact answer, for free |
| One fixed date | The expected answers would otherwise expire |
| One call at a time | The free Gemini limit counts requests per minute |
| A missing score is "not scored" | Counting it as 0 or as a pass would both be wrong |
| Low scores do not make the command return 1 | A judge's score varies. Only checks and missing scores are certain |

## Result file

```json
{
  "created": "2026-12-30T14:00:00+05:30",
  "agent_model": "google_genai:gemini-3.5-flash-lite",
  "judge_model": "gemini-3.5-flash-lite",
  "reference_date": "2026-10-15",
  "checks_passed": 7,
  "cases": 7,
  "metrics": {"task_completion": {"average": 0.9, "passed": 6, "scored": 7, "cases": 7}},
  "runs": [{"input": "...", "answer": "...", "tools_called": [{"name": "...", "args": {}}],
            "error": null, "problems": [],
            "scores": {"task_completion": {"score": 0.9, "threshold": 0.8, "passed": true, "reason": "...", "error": null}}}]
}
```

The numbers are an example, not a result.

## Setup

This folder is a member of the EvalX workspace. It shares the main folder's `.venv` and `uv.lock`, so its own `uv.lock` is no longer used. It imports only `evalx.gemini` and `evalx.keys` from the RAG side. The code is shared, the key is not: this system never uses the main folder's `.env`.

## Limits of the design

- The trace scores of finished cases are lost if the run is stopped before the last case. The answers and checks are kept.
- The agent keeps conversations in memory only.
- The sample purchases are a Python dictionary and the refund record is a local file. A real system needs a shared database and a signed-in user.
