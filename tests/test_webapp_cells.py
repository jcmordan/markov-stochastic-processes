"""The two code cells of the web-app notebook section, run outside a kernel without Gradio."""
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from markov_labor import markov

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
MISSING_BUILD = "Gradio is not installed here, so the web app was not built. Use the calculator above."
MISSING_LAUNCH = "Web app not available (Gradio is not installed). Use the calculator above."


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(SCRIPTS))
    return module


def _namespace() -> dict:
    return {"WORKERS": 1_000, "Q_JOB_LOSS": 0.0141, "AT_LEAST": 20, "P_EXIT": 0.2, "IN_COLAB": False, "os": os,
            **_markov_namespace()}


def test_without_gradio_each_cell_prints_one_clear_line_and_nothing_raises(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "gradio", None)
    cells = _load("cells_webapp")
    namespace = _namespace()
    exec(cells.BUILD_CODE, namespace)  # noqa: S102 - our own notebook cell
    assert capsys.readouterr().out.splitlines() == [MISSING_BUILD]
    exec(cells.LAUNCH_CODE, namespace)  # noqa: S102
    assert capsys.readouterr().out.splitlines() == [MISSING_LAUNCH]
    assert namespace["web_demo"] is None


def _markov_namespace() -> dict:
    p_normal = np.array([[0.90, 0.05, 0.05], [0.30, 0.50, 0.20], [0.10, 0.05, 0.85]])
    p_covid = np.array([[0.80, 0.15, 0.05], [0.20, 0.60, 0.20], [0.10, 0.10, 0.80]])
    stationary = {key: markov.stationary_by_eigenvector(p) for key, p in (("normal", p_normal), ("covid", p_covid))}
    models = {"covid": SimpleNamespace(P=p_covid, stationary=stationary["covid"])}
    return {"P_NORMAL": p_normal, "PI_NORMAL": stationary["normal"], "MODELS": models}


def test_the_markov_check_cell_prints_pass_lines_without_gradio(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "gradio", None)
    cells = _load("cells_webapp")
    exec(cells.MARKOV_CHECK_CODE, _markov_namespace())  # noqa: S102 - our own notebook cell
    lines = capsys.readouterr().out.splitlines()
    assert lines and all(line.startswith("PASS: ") for line in lines)
    text = "\n".join(lines)
    for expected in ("matrix_power", "n = 6", "n = 120", "row sums", "PI_NORMAL", "covid", "unemployment_rate"):
        assert expected in text
    assert len([line for line in lines if "matrix_power" in line]) == 4  # two periods x two horizons


def test_the_markov_check_cell_fails_loudly_when_an_answer_is_wrong(monkeypatch):
    from markov_labor import markov_app

    cells = _load("cells_webapp")
    monkeypatch.setattr(markov_app, "status_chances", lambda status, months, P: np.array([1.0, 0.0, 0.0]))
    with pytest.raises(AssertionError):
        exec(cells.MARKOV_CHECK_CODE, _markov_namespace())  # noqa: S102


def test_the_markov_check_cell_follows_the_build_cell_and_never_saves():
    cells = _load("cells_webapp")
    kinds = [text for _kind, text in cells.CELLS_WEBAPP]
    assert kinds.index(cells.MARKOV_CHECK_CODE) == kinds.index(cells.BUILD_CODE) + 1
    assert "gradio" not in cells.MARKOV_CHECK_CODE.lower()
    assert not any(word in cells.MARKOV_CHECK_CODE for word in ("record(", "save_", "show_and_save"))


def test_the_build_cell_passes_the_two_fitted_matrices():
    code = _load("cells_webapp").BUILD_CODE
    assert 'markov=calculator_web.MarkovDefaults({"normal": P_NORMAL, "covid": MODELS["covid"].P})' in code
    assert "months=" not in code


def test_the_section_text_mentions_the_two_new_questions():
    text = _load("cells_webapp").WEBAPP_MD
    assert "in N months" in text and "long run" in text


def test_the_section_sits_between_the_checks_and_the_summary():
    texts = [text for _kind, text in _load("notebook_cells").CELLS]
    index = {name: next(i for i, text in enumerate(texts) if f'<a id="{name}">' in text)
             for name in ("checks", "webapp", "summary")}
    assert index["checks"] < index["webapp"] < index["summary"]
    assert any("[Probability web app ★](#webapp)" in text for text in texts)


def test_the_section_cells_are_not_part_of_saved_outputs():
    cells = _load("cells_webapp")
    code = cells.BUILD_CODE + cells.LAUNCH_CODE
    assert not any(word in code for word in ("record(", "save_", "show_and_save"))
