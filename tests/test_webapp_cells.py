"""The two code cells of the web-app notebook section, run outside a kernel without Gradio."""
import importlib.util
import os
import sys
from pathlib import Path

import pytest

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
    return {"WORKERS": 1_000, "Q_JOB_LOSS": 0.0141, "AT_LEAST": 20, "P_EXIT": 0.2, "IN_COLAB": False, "os": os}


def test_without_gradio_each_cell_prints_one_clear_line_and_nothing_raises(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "gradio", None)
    cells = _load("cells_webapp")
    namespace = _namespace()
    exec(cells.BUILD_CODE, namespace)  # noqa: S102 - our own notebook cell
    assert capsys.readouterr().out.splitlines() == [MISSING_BUILD]
    exec(cells.LAUNCH_CODE, namespace)  # noqa: S102
    assert capsys.readouterr().out.splitlines() == [MISSING_LAUNCH]
    assert namespace["web_demo"] is None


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
