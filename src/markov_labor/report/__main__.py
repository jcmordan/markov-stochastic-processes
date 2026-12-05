"""Command line: build the paper and the slides from the program's own outputs.

    python -m markov_labor.report                  # rerun the notebook, then build everything
    python -m markov_labor.report --skip-analysis  # use the current outputs/
    python -m markov_labor.report --only slides    # or: --only paper
    python -m markov_labor.report --lang es        # only the Spanish version (default: en and es)
"""
from __future__ import annotations

import argparse
import sys

from markov_labor.data import PROJECT_ROOT
from markov_labor.report.numbers import LANGUAGES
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


def build(only: str | None, languages: tuple[str, ...]) -> None:
    """Build the chosen deliverables in every chosen language."""
    for lang in languages:
        if only in (None, "paper"):
            print(f"Building the paper ({lang}):", build_paper(lang))
        if only in (None, "slides"):
            print(f"Building the slides ({lang}):", build_slides(lang=lang))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the paper (PDF) and slides (PPTX) from outputs/.")
    parser.add_argument("--skip-analysis", action="store_true", help="do not rerun the notebook")
    parser.add_argument("--only", choices=["paper", "slides"], help="build only one deliverable")
    parser.add_argument("--lang", choices=LANGUAGES, help="build only one language (default: all)")
    args = parser.parse_args(argv)

    if not args.skip_analysis:
        print("Running the notebook (fresh outputs)...")
        run_analysis()
    try:
        build(args.only, (args.lang,) if args.lang else LANGUAGES)
    except (RuntimeError, FileNotFoundError) as error:
        print(f"Build failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
