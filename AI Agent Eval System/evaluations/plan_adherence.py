"""Score only this metric. The same as: eval_all.py --metrics plan_adherence"""

import sys

from eval_all import main

if __name__ == "__main__":
    sys.exit(main(["--metrics", "plan_adherence", *sys.argv[1:]]))
