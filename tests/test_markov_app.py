"""Tests for markov_labor.markov_app: pure Markov answers for the probability web app (no Gradio)."""
import math
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from markov_labor import PROB_TOL, STATE_NAMES, STATES, calculator_app, linalg, markov, markov_app, plots  # noqa: E402

P_NORMAL = np.array([[0.95, 0.02, 0.03], [0.25, 0.55, 0.20], [0.05, 0.02, 0.93]])
P_COVID = np.array([[0.90, 0.06, 0.04], [0.20, 0.50, 0.30], [0.06, 0.04, 0.90]])
MATRICES = {"normal": P_NORMAL, "covid": P_COVID}
NMONTH, LONG = markov_app.SCENARIO_N_MONTHS, markov_app.SCENARIO_LONG_RUN
FORBIDDEN = ("π", "λ", "P(", "Pⁿ", "πP", "≤", "≥", "²", "³", "ⁿ")


def _ask(status="E", months=6, period="normal", scenario=NMONTH, matrices=MATRICES):
    return markov_app.answer_markov(scenario, status, months, period, matrices)


def _chart_texts(fig) -> list[str]:
    ax = fig.axes[0]
    texts = [ax.get_title(), ax.get_xlabel(), ax.get_ylabel()]
    texts += [t.get_text() for t in ax.get_xticklabels()] + [t.get_text() for t in ax.texts]
    legend = ax.get_legend()
    return texts + ([t.get_text() for t in legend.get_texts()] if legend else [])


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.mark.parametrize("period", ["normal", "covid"])
@pytest.mark.parametrize("months", [1, 6, 120])
@pytest.mark.parametrize("status", STATES)
def test_n_month_chances_equal_the_matrix_power_row(status, months, period):
    chances = markov_app.status_chances(status, months, MATRICES[period])
    expected = linalg.matrix_power(MATRICES[period], months)[STATES.index(status)]
    assert np.allclose(chances, expected, atol=PROB_TOL, rtol=0)
    assert abs(chances.sum() - 1.0) < PROB_TOL


def test_input_matrices_are_never_changed():
    before = {k: v.copy() for k, v in MATRICES.items()}
    _ask()
    _ask(scenario=LONG)
    markov_app.status_chances("U", 12, P_NORMAL)
    for key, matrix in MATRICES.items():
        assert np.array_equal(matrix, before[key])


@pytest.mark.parametrize("period", ["normal", "covid"])
def test_long_run_shares_equal_the_stationary_distribution(period):
    shares = markov_app.long_run_shares(MATRICES[period])
    assert np.allclose(shares, markov.stationary_by_eigenvector(MATRICES[period]), atol=PROB_TOL, rtol=0)
    assert abs(shares.sum() - 1.0) < PROB_TOL


@pytest.mark.parametrize("status, target, today", [
    ("E", "U", "employed"), ("U", "E", "unemployed"), ("N", "E", "not in the labor force")])
def test_headline_names_the_most_relevant_status(status, target, today):
    answer = _ask(status=status)
    chance = markov_app.status_chances(status, 6, P_NORMAL)[STATES.index(target)]
    assert answer.headline.startswith("## " + calculator_app.headline_text(chance))
    word = "employed" if target == "E" else "unemployed"
    assert f"If {today} today, the chance of being {word} in 6 months, with normal-years rules." in answer.headline


def test_headline_for_employed_today_reads_like_the_spec_example():
    answer = _ask(status="E", months=6)
    assert re.search(r"## About a [\d.]+% chance \(roughly 1 in [\d,]+\)", answer.headline)


def test_one_month_is_singular():
    assert "in 1 month," in _ask(months=1).headline


def test_comparison_line_gives_the_headline_number_under_the_other_period():
    covid_chance = markov_app.status_chances("E", 6, P_COVID)[1]
    expected = f"With COVID-shock rules: about {calculator_app.percent_text(covid_chance)}."
    assert _ask(period="normal").headline.endswith(expected)
    normal_chance = markov_app.status_chances("E", 6, P_NORMAL)[1]
    assert _ask(period="covid").headline.endswith(
        f"With normal-years rules: about {calculator_app.percent_text(normal_chance)}.")


def test_n_month_chart_has_three_coloured_bars_with_words_and_percents():
    answer = _ask(status="U", months=12, period="covid")
    ax = answer.figure.axes[0]
    chances = markov_app.status_chances("U", 12, P_COVID)
    assert len(ax.patches) == 3
    assert [p.get_facecolor()[:3] for p in ax.patches] == [matplotlib.colors.to_rgb(plots.STATE_COLORS[s]) for s in STATES]
    assert [t.get_text() for t in ax.get_xticklabels()] == [STATE_NAMES[s] for s in STATES]
    assert [t.get_text() for t in ax.texts] == [calculator_app.percent_text(c) for c in chances]
    title = ax.get_title()
    assert "unemployed" in title and "12 months" in title and "COVID shock" in title


def test_long_run_headline_gives_the_rate_and_the_shares():
    answer = _ask(scenario=LONG, period="normal")
    shares = markov_app.long_run_shares(P_NORMAL)
    rate = markov.unemployment_rate(shares)
    assert f"An unemployment rate of about {calculator_app.percent_text(rate)} in the long run" in answer.headline
    e, u, n = (calculator_app.percent_text(s) for s in shares)
    assert (f"If normal-years rules continued, about {e} of adults would be employed, "
            f"{u} unemployed and {n} not in the labor force.") in answer.headline
    covid_rate = markov.unemployment_rate(markov_app.long_run_shares(P_COVID))
    assert answer.headline.endswith(f"With COVID-shock rules: about {calculator_app.percent_text(covid_rate)}.")
    assert [t.get_text() for t in answer.figure.axes[0].texts] == [calculator_app.percent_text(s) for s in shares]


def test_long_run_ignores_status_and_months():
    assert _ask(scenario=LONG, status="nonsense", months=None).figure is not None


@pytest.mark.parametrize("scenario, period", [(NMONTH, "normal"), (NMONTH, "covid"), (LONG, "normal"), (LONG, "covid")])
def test_closed_answer_has_no_notation(scenario, period):
    answer = _ask(scenario=scenario, period=period)
    for text in [answer.headline] + _chart_texts(answer.figure):
        assert not any(bad in text for bad in FORBIDDEN), text


def test_math_for_n_months_lists_label_matrix_formula_and_row():
    math_text = _ask(status="U", months=6, period="covid").math
    row = markov_app.status_chances("U", 6, P_COVID)
    assert "COVID shock (2020-2021)" in math_text
    assert "0.9000  0.0600  0.0400" in math_text
    assert "π(n) = π(0) Pⁿ" in math_text
    assert "0.0000, 1.0000, 0.0000" in math_text
    assert ", ".join(f"{v:.4f}" for v in row) in math_text


def test_math_for_long_run_lists_label_matrix_equation_shares_and_rate():
    math_text = _ask(scenario=LONG, period="normal").math
    shares = markov_app.long_run_shares(P_NORMAL)
    assert "Normal years (1990-2019)" in math_text
    assert "0.9500  0.0200  0.0300" in math_text
    assert "πP = π, Σπ = 1" in math_text
    assert ", ".join(f"{v:.4f}" for v in shares) in math_text
    assert "rate = U / (E + U)" in math_text


def test_math_shows_only_the_chosen_period():
    assert "0.9000" not in _ask(period="normal").math


@pytest.mark.parametrize("months", [None, 0, 121, 2.5, -3, math.nan, math.inf, -math.inf, True, "6"])
def test_bad_months_give_one_input_error_line_and_no_figure(months):
    answer = _ask(months=months)
    assert answer.headline == "Input error: The number of months must be a whole number from 1 to 120."
    assert answer.math == "" and answer.figure is None
    assert "\n" not in answer.headline


def test_month_limits_are_accepted():
    assert _ask(months=markov_app.MIN_MONTHS).figure is not None
    assert _ask(months=markov_app.MAX_MARKOV_MONTHS).figure is not None


@pytest.mark.parametrize("kwargs, message", [
    ({"status": "X"}, markov_app.STATUS_MESSAGE),
    ({"status": None}, markov_app.STATUS_MESSAGE),
    ({"status": "Employed"}, markov_app.STATUS_MESSAGE),
    ({"period": "recovery"}, markov_app.PERIOD_MESSAGE),
    ({"period": None}, markov_app.PERIOD_MESSAGE),
    ({"matrices": None}, markov_app.NO_MATRICES_MESSAGE),
    ({"matrices": {}}, markov_app.NO_MATRICES_MESSAGE),
    ({"matrices": {"covid": P_COVID}}, markov_app.NO_MATRICES_MESSAGE),
    ({"scenario": "Roll a die"}, calculator_app.SCENARIO_MESSAGE),
])
def test_bad_status_period_matrices_or_scenario_give_one_plain_error(kwargs, message):
    answer = _ask(**kwargs)
    assert answer.headline == f"Input error: {message}"
    assert answer.math == "" and answer.figure is None


def test_a_matrix_that_is_not_stochastic_gives_an_input_error_not_a_traceback():
    bad = {"normal": np.ones((3, 3)), "covid": P_COVID}
    answer = _ask(matrices=bad)
    assert answer.headline.startswith("Input error:") and answer.figure is None


def test_missing_other_period_skips_the_comparison_line():
    answer = _ask(matrices={"normal": P_NORMAL})
    assert answer.figure is not None and "With COVID-shock rules" not in answer.headline


def test_choices_are_plain_words_mapped_to_keys():
    assert markov_app.STATUS_CHOICES == tuple((STATE_NAMES[s], s) for s in STATES)
    assert markov_app.PERIOD_CHOICES == (("Normal years", "normal"), ("COVID shock", "covid"))
    assert markov_app.MARKOV_SCENARIOS == (NMONTH, LONG)
    assert markov_app.DEFAULT_MARKOV_MONTHS == 6


def test_the_module_does_not_import_gradio():
    source = (markov_app.__file__ and open(markov_app.__file__, encoding="utf-8").read())
    assert "gradio" not in source


def test_public_text_helpers_keep_their_behaviour():
    assert calculator_app.percent_text(0.0263) == "2.63%"
    assert calculator_app.number(3, "m") == 3.0
    assert calculator_app.whole(4.0, "m", 1, 5) == 4
    with pytest.raises(ValueError):
        calculator_app.whole(6, "m", 1, 5)
