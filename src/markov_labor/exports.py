"""Save outputs for the paper (LaTeX/PDF) and the slides (PowerPoint).

- Figures: vector PDF (sharp at any size, for LaTeX) + 300-dpi PNG (for slides).
- Tables: CSV (data) + LaTeX booktabs (ready to \\input in the paper).
- Numbers: one JSON file, outputs/results.json, updated key by key.
"""
from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from markov_labor.data import PROJECT_ROOT

OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"
TABLES_DIR: Path = OUTPUTS_DIR / "tables"
RESULTS_PATH: Path = OUTPUTS_DIR / "results.json"
PNG_DPI: int = 300
DEFAULT_DIGITS: int = 4
SAFE_NAME = re.compile(r"^[a-z0-9][a-z0-9_]*$")
LATEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
                 "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\^{}"}


def _check_name(name: str) -> str:
    if not SAFE_NAME.match(name):
        raise ValueError(f"Output name '{name}' must use only a-z, 0-9 and '_'.")
    return name


def save_figure(fig: Figure, name: str, folder: Path = FIGURES_DIR) -> tuple[Path, Path]:
    """Save a figure as <name>.pdf (vector) and <name>.png (300 dpi). Returns both paths."""
    _check_name(name)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    pdf_path, png_path = folder / f"{name}.pdf", folder / f"{name}.png"
    fig.savefig(pdf_path, bbox_inches="tight", metadata={"CreationDate": None})  # same input -> same file
    fig.savefig(png_path, dpi=PNG_DPI, bbox_inches="tight")
    return pdf_path, png_path


def _latex_escape(text: str) -> str:
    return "".join(LATEX_SPECIAL.get(ch, ch) for ch in str(text))


def _format_cell(value: Any, digits: int) -> str:
    if isinstance(value, (float, np.floating)):
        return "--" if math.isnan(value) else f"{value:.{digits}f}"
    return _latex_escape(value)


def to_latex_table(table: pd.DataFrame, digits: int = DEFAULT_DIGITS) -> str:
    """Turn a table into a LaTeX booktabs tabular (no extra packages besides booktabs)."""
    align = "".join("r" if pd.api.types.is_numeric_dtype(table[c]) else "l" for c in table.columns)
    header = " & ".join(_latex_escape(c) for c in table.columns) + r" \\"
    body = [" & ".join(_format_cell(v, digits) for v in row) + r" \\"
            for row in table.itertuples(index=False)]
    lines = [rf"\begin{{tabular}}{{{align}}}", r"\toprule", header, r"\midrule",
             *body, r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def save_table(
    table: pd.DataFrame, name: str, folder: Path = TABLES_DIR, digits: int = DEFAULT_DIGITS
) -> tuple[Path, Path]:
    """Save a table as <name>.csv and <name>.tex. Returns both paths."""
    _check_name(name)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    csv_path, tex_path = folder / f"{name}.csv", folder / f"{name}.tex"
    table.to_csv(csv_path, index=False)
    tex_path.write_text(to_latex_table(table, digits))
    return csv_path, tex_path


def _to_json_value(value: Any) -> Any:
    """Convert numpy / pandas values to plain JSON values (NaN -> null)."""
    if isinstance(value, dict):
        return {str(k): _to_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_to_json_value(v) for v in np.asarray(value, dtype=object).tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if math.isnan(value) else float(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def update_results(new_values: dict[str, Any], path: Path = RESULTS_PATH) -> dict[str, Any]:
    """Merge new key numbers into results.json (keys are replaced, others are kept)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    current = json.loads(path.read_text()) if path.exists() else {}
    merged = {**current, **_to_json_value(new_values)}
    merged["_meta"] = {"generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    path.write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n")
    return merged
