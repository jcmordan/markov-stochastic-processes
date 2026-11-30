"""Build demo.ipynb from the cells below (run: .venv/bin/python scripts/build_notebook.py).

Keeping the notebook as Python strings makes it easy to review and to change.
Cell text lives in scripts/notebook_cells.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from notebook_cells import CELLS  # noqa: E402

NOTEBOOK_PATH = ROOT / "demo.ipynb"


def build() -> nbformat.NotebookNode:
    """Turn the (kind, text) list into a notebook with Colab metadata."""
    nb = nbformat.v4.new_notebook()
    nb.metadata = {
        "colab": {"provenance": [], "toc_visible": True},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }
    for kind, text in CELLS:
        text = text.strip("\n")
        cell = nbformat.v4.new_markdown_cell(text) if kind == "md" else nbformat.v4.new_code_cell(text)
        nb.cells.append(cell)
    return nb


if __name__ == "__main__":
    notebook = build()
    nbformat.validate(notebook)
    nbformat.write(notebook, NOTEBOOK_PATH)
    print(f"Wrote {NOTEBOOK_PATH.name} with {len(notebook.cells)} cells.")
