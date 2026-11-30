"""Allow `python -m markov_labor <command>`. See markov_labor.cli for the commands."""
import sys

from markov_labor.cli import main

if __name__ == "__main__":
    sys.exit(main())
