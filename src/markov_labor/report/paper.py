"""Build the IEEE paper: write the numbers file, compile LaTeX, copy the PDF to deliverables/.

There is one paper per language (English is the main one, Spanish is a translation). Both use the
same figures and the same named numbers; only the text and the month names change.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import NamedTuple

from markov_labor.report import PAPER_DIR, PAPER_PDF, PAPER_PDF_ES
from markov_labor.report import numbers as nb

BUILD_DIR = PAPER_DIR / "build"
LATEX_TIMEOUT_SECONDS = 300


class PaperVariant(NamedTuple):
    """The files of one language: main LaTeX file, its sections folder, numbers file and final PDF."""

    main_tex: str
    sections_dir: str
    numbers_tex: Path
    output: Path


VARIANTS: dict[str, PaperVariant] = {
    "en": PaperVariant("main.tex", "sections", PAPER_DIR / "generated" / "numbers.tex", PAPER_PDF),
    "es": PaperVariant("main_es.tex", "sections_es", PAPER_DIR / "generated" / "numbers_es.tex", PAPER_PDF_ES),
}


def _variant(lang: str) -> PaperVariant:
    nb.check_language(lang)
    return VARIANTS[lang]


def write_numbers(lang: str = "en", results_path: Path | None = None) -> Path:
    """Write the numbers file of one language from results.json."""
    results = nb.load_results() if results_path is None else nb.load_results(results_path)
    return nb.write_latex_macros(nb.build_numbers(results, lang), _variant(lang).numbers_tex)


def compile_paper(lang: str = "en", output: Path | None = None) -> Path:
    """Run latexmk (pdflatex) and copy the PDF. Raises RuntimeError with the log tail on failure."""
    variant = _variant(lang)
    if shutil.which("latexmk") is None:
        raise RuntimeError("latexmk not found. Install a LaTeX distribution (MacTeX or TeX Live).")
    command = ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error",
               f"-outdir={BUILD_DIR}", variant.main_tex]
    result = subprocess.run(command, cwd=PAPER_DIR, capture_output=True, text=True,
                            encoding="utf-8", errors="replace",  # LaTeX logs are not always UTF-8
                            timeout=LATEX_TIMEOUT_SECONDS, check=False)
    pdf = BUILD_DIR / Path(variant.main_tex).with_suffix(".pdf")
    if result.returncode != 0 or not pdf.exists():
        tail = "\n".join(result.stdout.splitlines()[-30:])
        raise RuntimeError(f"LaTeX failed for {variant.main_tex} (exit {result.returncode}). Last lines:\n{tail}")
    target = variant.output if output is None else Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(pdf, target)
    return target


def build_paper(lang: str = "en") -> Path:
    """Numbers file + compile for one language. Returns the path of the final PDF."""
    write_numbers(lang)
    return compile_paper(lang)
