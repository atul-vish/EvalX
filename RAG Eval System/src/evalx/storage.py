"""JSONL files that are filled one paid row at a time and can be resumed."""

import json

from .config import EvalxError


def read_rows(path):
    with open(path, "r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def partial_file(output_file):
    """Where rows are kept until all of them are done."""
    return output_file.with_suffix(".partial.jsonl")


def count_done(output_file, inputs):
    """Count the inputs that already have a saved row.

    A saved row holds everything from its input plus what was paid for, so a
    row that disagrees with its input was made from something else.
    """
    finished = output_file.exists()
    path = output_file if finished else partial_file(output_file)

    if not path.exists():
        return 0

    saved = read_rows(path)

    same = len(saved) == len(inputs) if finished else len(saved) <= len(inputs)
    same = same and all(
        row.get(key) == value
        for given, row in zip(inputs, saved)
        for key, value in given.items()
    )

    if not same:
        raise EvalxError(
            f"{path} was made from different questions, answers or settings. "
            "Rename or move it to do this step again."
        )

    return len(saved)


def complete_rows(output_file, inputs, make_row):
    """Make the missing rows, saving each one before paying for the next."""
    if not inputs:
        raise EvalxError(f"There is nothing to put in {output_file}.")

    done = count_done(output_file, inputs)

    if output_file.exists():
        print(f"Already done: {output_file}")
        return

    if done:
        print(f"Resuming: {done} of {len(inputs)} are already saved.")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    partial = partial_file(output_file)

    with open(partial, "a", encoding="utf-8") as file:
        for given in inputs[done:]:
            file.write(json.dumps(make_row(given), ensure_ascii=False) + "\n")
            file.flush()

    partial.replace(output_file)
    print(f"Saved {len(inputs)} rows to {output_file}")
