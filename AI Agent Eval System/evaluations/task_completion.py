"""Score only this metric. The same as: eval_all.py --metrics task_completion"""

import sys

from eval_all import main

if __name__ == "__main__":
    sys.exit(main(["--metrics", "task_completion", *sys.argv[1:]]))
