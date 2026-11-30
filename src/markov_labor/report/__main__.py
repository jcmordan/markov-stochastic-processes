"""Command line: build the paper and the slides from the program's own outputs.

    python -m markov_labor.report                  # rerun the notebook, then build both
    python -m markov_labor.report --skip-analysis  # use the current outputs/
    python -m markov_labor.report --only slides    # or: --only paper
"""
from __future__ import annotations

import argparse
import sys

from markov_labor.data import PROJECT_ROOT
from markov_labor.report.paper import build_paper
from markov_labor.report.slides import build_slides

NOTEBOOK = PROJECT_ROOT / "demo.ipynb"
CELL_TIMEOUT_SECONDS = 300


def run_analysis() -> None:
    """Execute demo.ipynb so outputs/ (figures, tables, results.json) are fresh."""
    import nbformat
    from nbclient import NotebookClient

    notebook = nbformat.read(NOTEBOOK, as_version=4)
    NotebookClient(notebook, timeout=CELL_TIMEOUT_SECONDS, kernel_name="python3",
                   resources={"metadata": {"path": str(PROJECT_ROOT)}}).execute()
    nbformat.write(notebook, NOTEBOOK)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the paper (PDF) and slides (PPTX) from outputs/.")
    parser.add_argument("--skip-analysis", action="store_true", help="do not rerun the notebook")
    parser.add_argument("--only", choices=["paper", "slides"], help="build only one deliverable")
    args = parser.parse_args(argv)

    if not args.skip_analysis:
        print("1/3 Running the notebook (fresh outputs)...")
        run_analysis()
    try:
        if args.only in (None, "paper"):
            print("2/3 Building the paper:", build_paper())
        if args.only in (None, "slides"):
            print("3/3 Building the slides:", build_slides())
    except (RuntimeError, FileNotFoundError) as error:
        print(f"Build failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
