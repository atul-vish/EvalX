"""Kept so the old command still works. Same as: evalx score v1"""

import sys

from evalx.cli import main

if __name__ == "__main__":
    sys.exit(main(["score", *sys.argv[1:]]))
