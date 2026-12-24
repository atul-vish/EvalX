"""Kept so the old command still works. Same as: evalx compare --old

With --reruns it is the same as: evalx compare
"""

import sys

from evalx.cli import main

if __name__ == "__main__":
    reruns = "--reruns" in sys.argv[1:]
    sys.exit(main(["compare"] if reruns else ["compare", "--old"]))
