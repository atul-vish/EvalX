"""Loads this folder's own key. Import this before DeepEval."""

from pathlib import Path

from evalx.keys import load_keys

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"

if not load_keys(ENV_FILE):
    print(f"No Google key in {ENV_FILE}. The main folder's key is not used instead.")
