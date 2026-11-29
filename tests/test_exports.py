"""Tests for markov_labor.exports: figures, tables and results.json for the paper and slides."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from markov_labor import exports  # noqa: E402


def test_save_figure_writes_vector_pdf_and_png(tmp_path: Path):
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    paths = exports.save_figure(fig, "test_line", tmp_path)
    assert [p.suffix for p in paths] == [".pdf", ".png"]
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)
    assert paths[0].read_bytes().startswith(b"%PDF")


@pytest.mark.parametrize("bad", ["", "../escape", "with space", "UPPER"])
def test_save_figure_rejects_unsafe_names(tmp_path: Path, bad: str):
    fig, _ = plt.subplots()
    with pytest.raises(ValueError, match="name"):
        exports.save_figure(fig, bad, tmp_path)


def test_save_table_writes_csv_and_booktabs_latex(tmp_path: Path):
    table = pd.DataFrame({"state": ["E", "U"], "share": [0.61694, 0.03790]})
    csv_path, tex_path = exports.save_table(table, "shares", tmp_path, digits=3)
    assert pd.read_csv(csv_path).shape == (2, 2)
    tex = tex_path.read_text()
    assert "\\toprule" in tex and "\\bottomrule" in tex
    assert "0.617" in tex and "0.038" in tex


def test_latex_escapes_special_characters():
    table = pd.DataFrame({"name_1": ["50% & up"]})
    tex = exports.to_latex_table(table)
    assert "name\\_1" in tex and "50\\% \\& up" in tex


def test_results_json_converts_numpy_and_merges(tmp_path: Path):
    path = tmp_path / "results.json"
    exports.update_results({"pi": np.array([0.6, 0.4]), "n": np.int64(3)}, path)
    exports.update_results({"rate": np.float64(0.05)}, path)
    saved = json.loads(path.read_text())
    assert saved["pi"] == [0.6, 0.4]
    assert saved["n"] == 3
    assert saved["rate"] == 0.05
    assert "generated_at" in saved["_meta"]


def test_results_json_replaces_nan_with_null(tmp_path: Path):
    path = tmp_path / "results.json"
    exports.update_results({"x": float("nan")}, path)
    assert json.loads(path.read_text())["x"] is None
