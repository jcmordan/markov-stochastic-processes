"""Build the paper (PDF) and slides (PPTX) from the program's outputs.

    .venv/bin/python scripts/build_report.py                  # rerun the notebook, then build both
    .venv/bin/python scripts/build_report.py --skip-analysis  # use the current outputs/
    .venv/bin/python scripts/build_report.py --only slides    # or: --only paper
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from markov_labor.report.__main__ import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
