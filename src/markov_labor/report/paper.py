"""Build the IEEE paper: write the numbers file, compile LaTeX, copy the PDF to deliverables/."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from markov_labor.report import PAPER_DIR, PAPER_PDF
from markov_labor.report import numbers as nb

MAIN_TEX = "main.tex"
NUMBERS_TEX = PAPER_DIR / "generated" / "numbers.tex"
BUILD_DIR = PAPER_DIR / "build"
LATEX_TIMEOUT_SECONDS = 300


def write_numbers(results_path: Path | None = None) -> Path:
    """Write generated/numbers.tex from results.json."""
    results = nb.load_results() if results_path is None else nb.load_results(results_path)
    return nb.write_latex_macros(nb.build_numbers(results), NUMBERS_TEX)


def compile_paper(output: Path = PAPER_PDF) -> Path:
    """Run latexmk (pdflatex) and copy the PDF. Raises RuntimeError with the log tail on failure."""
    if shutil.which("latexmk") is None:
        raise RuntimeError("latexmk not found. Install a LaTeX distribution (MacTeX or TeX Live).")
    command = ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error",
               f"-outdir={BUILD_DIR}", MAIN_TEX]
    result = subprocess.run(command, cwd=PAPER_DIR, capture_output=True, text=True,
                            encoding="utf-8", errors="replace",  # LaTeX logs are not always UTF-8
                            timeout=LATEX_TIMEOUT_SECONDS, check=False)
    pdf = BUILD_DIR / "main.pdf"
    if result.returncode != 0 or not pdf.exists():
        tail = "\n".join(result.stdout.splitlines()[-30:])
        raise RuntimeError(f"LaTeX failed (exit {result.returncode}). Last lines:\n{tail}")
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(pdf, output)
    return output


def build_paper() -> Path:
    """Numbers file + compile. Returns the path of the final PDF."""
    write_numbers()
    return compile_paper()
