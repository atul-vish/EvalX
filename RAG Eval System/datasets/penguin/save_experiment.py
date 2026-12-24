"""Kept so the old command still works. Same as: evalx save v1"""

import sys

from evalx.cli import main

if __name__ == "__main__":
    sys.exit(main(["save", *sys.argv[1:]]))
