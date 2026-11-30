"""Build the deliverables (IEEE paper PDF and PowerPoint slides) from outputs/.

Run:  python -m markov_labor.report            (reruns the notebook first)
      python -m markov_labor.report --skip-analysis
"""
from markov_labor.data import PROJECT_ROOT

REPORT_DIR = PROJECT_ROOT / "report"
PAPER_DIR = REPORT_DIR / "paper"
DELIVERABLES_DIR = PROJECT_ROOT / "deliverables"
FILE_PREFIX = "NeuralMinds_EST8515"
PAPER_PDF = DELIVERABLES_DIR / f"{FILE_PREFIX}_Paper.pdf"
SLIDES_PPTX = DELIVERABLES_DIR / f"{FILE_PREFIX}_Slides.pptx"

__all__ = ["REPORT_DIR", "PAPER_DIR", "DELIVERABLES_DIR", "PAPER_PDF", "SLIDES_PPTX"]
