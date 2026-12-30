"""Score only this metric. The same as: eval_all.py --metrics step_efficiency"""

import sys

from eval_all import main

if __name__ == "__main__":
    sys.exit(main(["--metrics", "step_efficiency", *sys.argv[1:]]))
