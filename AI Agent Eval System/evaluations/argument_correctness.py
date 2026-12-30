"""Score only this metric. The same as: eval_all.py --metrics argument_correctness"""

import sys

from eval_all import main

if __name__ == "__main__":
    sys.exit(main(["--metrics", "argument_correctness", *sys.argv[1:]]))
