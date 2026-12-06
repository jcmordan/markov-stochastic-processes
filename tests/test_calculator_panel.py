"""The calculator cell of the notebook (widgets glue), driven outside a kernel."""
import importlib.util
from pathlib import Path

import ipywidgets as widgets
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from markov_labor import plots  # noqa: E402

CELLS = Path(__file__).resolve().parents[1] / "scripts" / "cells_calculator.py"
PROJECT = {"WORKERS": 1_000, "Q_JOB_LOSS": 0.0141, "LOSERS_MEAN": 14.1, "P_EXIT": 0.2, "RATE": 0.25, "AT_LEAST": 20}


def _cell_code() -> str:
    spec = importlib.util.spec_from_file_location("cells_calculator", CELLS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CALC_CODE


def _show(fig) -> None:
    plt.close(fig)


@pytest.fixture()
def panel():
    """The panel as the notebook builds it, with the globals the earlier cells provide."""
    namespace = {**PROJECT, "widgets": widgets, "WIDE": {"description_width": "initial"}, "plots": plots,
                 "display": lambda *_a, **_k: None, "Markdown": str, "show": _show}
    exec(_cell_code(), namespace)  # noqa: S102 - our own notebook cell
    return namespace["calculator_panel"]


def test_reset_puts_the_project_values_back(panel):
    panel.controls["n"].value = 50
    panel.controls["dist"].value = "poisson"
    panel.reset()
    assert panel.read_values() == panel.defaults
    assert panel.defaults["n"] == PROJECT["WORKERS"] and panel.defaults["k"] == PROJECT["AT_LEAST"]


def test_layout_has_selectors_then_parameters_then_points_with_reset_last(panel):
    selectors, parameters, points, out = panel.layout.children
    assert list(selectors.children) == [panel.controls["dist"], panel.controls["query"]]
    assert panel.controls["n"] in parameters.children
    assert points.children[-1] is panel.reset_button
    assert panel.reset_button.button_style == ""  # secondary, not primary
    assert out is panel.out


def test_exponential_disables_the_boxes_that_do_not_apply(panel):
    panel.controls["dist"].value = "exponential"
    assert panel.controls["n"].disabled and panel.controls["k"].disabled
    assert not panel.controls["rate"].disabled and not panel.controls["x"].disabled


def test_a_failed_reset_does_not_freeze_the_panel(panel):
    good = panel.defaults
    panel.defaults = {**good, "n": "not a number"}  # the widget refuses it halfway through the reset
    with pytest.raises(Exception):
        panel.reset()
    panel.defaults = good
    seen = []
    panel.render = seen.append  # the observers call self.render at change time
    panel.controls["k"].value = 21
    assert seen, "a change after a failed reset must still redraw"
