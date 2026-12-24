"""Kept so the old command still works. Same as: evalx run v1"""

import sys

from evalx.cli import main

if __name__ == "__main__":
    sys.exit(main(["run", *sys.argv[1:]]))
