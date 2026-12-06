"""The plain-language handler behind the probability web app (no Gradio needed)."""
import math
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from markov_labor import calculator as calc  # noqa: E402
from markov_labor import calculator_app as app  # noqa: E402
from markov_labor import inference as inf  # noqa: E402
from markov_labor import random_vars as rv  # noqa: E402

PROB_TOL = 1e-9
JOB_LOSS_PCT = 1.41  # percent, as typed in the page
EXIT_PCT = 20.0
WORKERS = 1_000
QUESTIONS = ("equal", "at_most", "at_least", "between")
FORBIDDEN = ("λ", "μ", "σ", "P(", "E[", "Var", "≤", "≥")


def _ask(scenario=app.JOBS, method="binomial", question="at_least", workers=WORKERS,
         chance_pct=JOB_LOSS_PCT, k=20, a=10, b=20):
    return app.answer(scenario, method, question, workers, chance_pct, k, a, b)


def _figure_texts(fig) -> list[str]:
    ax = fig.axes[0]
    return [ax.get_title(), ax.get_xlabel(), ax.get_ylabel(), *[t.get_text() for t in ax.get_legend().get_texts()]]


def _is_plain(text: str) -> bool:
    return not any(token in text for token in FORBIDDEN)


def _expected(scenario, method, question):
    """The calculator result for the converted inputs (percent / 100, rate = workers x chance, ...)."""
    points = {"k": 20, "a": 10, "b": 20}
    if scenario == app.TIME:
        points = {"k": 6, "a": 2, "b": 6}
    q = JOB_LOSS_PCT / 100
    if method == "binomial" or method == "normal":
        return calc.calculate(method, question, n=WORKERS, p=q, **points)
    if method == "poisson":
        return calc.calculate("poisson", question, rate=WORKERS * q, **points)
    if method == "geometric":
        return calc.calculate("geometric", question, p=EXIT_PCT / 100, **points)
    return calc.calculate("exponential", question, rate=rv.exponential_rate(EXIT_PCT / 100), **points)


CASES = [(app.JOBS, m, q) for m in ("binomial", "poisson", "normal") for q in QUESTIONS] + \
        [(app.TIME, m, q) for m in ("geometric", "exponential") for q in QUESTIONS]


def _ask_case(scenario, method, question):
    if scenario == app.JOBS:
        return _ask(scenario, method, question)
    return _ask(scenario, method, question, chance_pct=EXIT_PCT, k=6, a=2, b=6)


def test_default_page_matches_the_topic_8_binomial_tail():
    result = _ask()
    tail = inf.binomial_at_least(20, WORKERS, JOB_LOSS_PCT / 100)
    assert abs(calc.calculate("binomial", "at_least", n=WORKERS, p=0.0141, k=20).probability - tail) < PROB_TOL
    assert calc.format_probability(tail) in result.math
    assert result.headline.startswith("## About a ")
    assert re.search(r"About a \d+(\.\d+)?% chance \(roughly 1 in [\d,]+\)", result.headline)
    plt.close(result.figure)


def test_headline_holds_a_plain_sentence_and_a_percent():
    headline = _ask().headline
    assert "Out of 1,000 workers, the chance that 20 or more lose their job next month." in headline
    assert "%" in headline


@pytest.mark.parametrize("scenario, method, question", CASES)
def test_every_scenario_method_and_question_matches_the_calculator(scenario, method, question):
    expected = _expected(scenario, method, question)
    result = _ask_case(scenario, method, question)
    try:
        assert calc.format_probability(expected.probability) in result.math
    finally:
        plt.close(result.figure)


def test_percent_is_turned_into_a_fraction_and_the_poisson_rate_is_workers_times_chance():
    binomial = _ask(chance_pct=1.41)
    poisson = _ask(method="poisson", chance_pct=1.41)
    assert "p = 0.0141" in binomial.math
    assert f"λ = {WORKERS * 0.0141:.4g}" in poisson.math
    plt.close(binomial.figure)
    plt.close(poisson.figure)


def test_continuous_time_uses_the_rate_that_matches_the_monthly_chance():
    result = _ask(app.TIME, "exponential", "at_least", chance_pct=EXIT_PCT, k=6)
    assert f"λ = {rv.exponential_rate(0.2):.4g}" in result.math
    plt.close(result.figure)


@pytest.mark.parametrize("scenario, method, question", CASES)
def test_the_headline_and_the_chart_use_no_notation(scenario, method, question):
    result = _ask_case(scenario, method, question)
    try:
        assert _is_plain(result.headline)
        assert all(_is_plain(text) for text in _figure_texts(result.figure))
    finally:
        plt.close(result.figure)


def test_chart_names_the_region_in_words_with_its_percent():
    result = _ask()
    title, xlabel, ylabel, *legend = _figure_texts(result.figure)
    assert title == "Out of 1,000 workers: chance of each number of job losses"
    assert xlabel == "Number of workers who lose their job"
    assert ylabel == "Chance"
    assert any(text.startswith("20 or more lose their job (") and text.endswith("%)") for text in legend)
    plt.close(result.figure)


def test_time_chart_has_its_own_plain_axis():
    result = _ask(app.TIME, "geometric", "at_most", chance_pct=EXIT_PCT, k=6)
    assert _figure_texts(result.figure)[1] == "Months until finding work"
    plt.close(result.figure)


def test_math_details_hold_model_event_numbers_and_formula():
    result = _ask()
    for part in ("Binomial(n = 1,000, p = 0.0141)", "P(X ≥ 20)", "E = ", "Var = ", "σ = ", "Formula",
                 "1 − P(X ≤ 19)"):
        assert part in result.math
    plt.close(result.figure)


def test_math_details_of_the_bell_curve_show_the_exact_binomial_and_the_class_rule_warning():
    exact = calc.calculate("binomial", "at_least", n=20, p=0.1, k=5).probability
    result = _ask(method="normal", workers=20, chance_pct=10, k=5)
    assert f"Exact Binomial: {calc.format_probability(exact)}" in result.math
    assert calc.NORMAL_WARNING in result.math
    plt.close(result.figure)


@pytest.mark.parametrize("probability, expected", [
    (0.0, "No chance (0%)"),
    (3.2e-9, "Less than 1 in a million"),
    (0.057, "About a 5.7% chance (roughly 1 in 18)"),
    (0.6, "About a 60% chance (about 6 in 10)"),
    (0.999, "Almost certain (over 99.5%)"),
    (0.995, "Almost certain (over 99.5%)"),
    (1e-6, "About a 0.0001% chance (roughly 1 in 1,000,000)"),
    (0.0792, "About a 7.92% chance (roughly 1 in 13)"),
    (0.98, "About a 98% chance (nearly every time)"),
])
def test_headline_wording(probability, expected):
    assert app.headline_text(probability) == expected


def test_a_tiny_chance_hides_the_scientific_number_until_the_math_is_open():
    result = _ask(k=45)
    assert "Less than 1 in a million" in result.headline
    assert "e-" not in result.headline
    assert "e-" in result.math
    plt.close(result.figure)


def test_one_exact_instant_in_continuous_time_is_practically_zero():
    result = _ask(app.TIME, "exponential", "equal", chance_pct=EXIT_PCT, k=6)
    assert "practically zero" in result.headline
    assert "within" in result.headline and "between" in result.headline
    assert _is_plain(result.headline)
    plt.close(result.figure)


@pytest.mark.parametrize("overrides, text", [
    ({"workers": None}, "The number of workers must be a whole number between 1 and 100,000."),
    ({"workers": -5}, "The number of workers must be a whole number between 1 and 100,000."),
    ({"workers": 0}, "The number of workers must be a whole number between 1 and 100,000."),
    ({"workers": 10.5}, "The number of workers must be a whole number between 1 and 100,000."),
    ({"workers": 100_001}, "The number of workers must be a whole number between 1 and 100,000."),
    ({"workers": math.nan}, "The number of workers must be a whole number between 1 and 100,000."),
    ({"chance_pct": None}, "The monthly chance of losing the job must be between 0% and 100%."),
    ({"chance_pct": -1}, "The monthly chance of losing the job must be between 0% and 100%."),
    ({"chance_pct": 101}, "The monthly chance of losing the job must be between 0% and 100%."),
    ({"k": None}, "The number of job losses must be a whole number from 0 to 100,000."),
    ({"k": -2}, "The number of job losses must be a whole number from 0 to 100,000."),
    ({"k": 2.5}, "The number of job losses must be a whole number from 0 to 100,000."),
    ({"k": 1e300}, "The number of job losses must be a whole number from 0 to 100,000."),
    ({"question": "between", "a": 30, "b": 10}, "\"From\" must not be larger than \"to\"."),
    ({"question": "between", "a": None}, "\"From\" must be a whole number from 0 to 100,000."),
    ({"question": "between", "a": 0, "b": 1e15}, "\"To\" must be a whole number from 0 to 100,000."),
    ({"method": "poisson", "workers": 100_000, "chance_pct": 50},
     "Too many expected job losses for the quick estimate; use Exact."),
    ({"method": "poisson", "chance_pct": 0},
     "The quick estimate needs a monthly chance above 0%."),
    ({"method": "normal", "chance_pct": 0},
     "The bell-curve estimate needs a monthly chance above 0% and below 100%."),
])
def test_bad_numbers_give_one_plain_input_error_and_no_chart(overrides, text):
    result = _ask(**overrides)
    assert result.headline == f"Input error: {text}"
    assert "\n" not in result.headline
    assert result.math == ""
    assert result.figure is None


@pytest.mark.parametrize("overrides, text", [
    ({"chance_pct": 0}, "The monthly chance of finding work must be above 0% and at most 100%."),
    ({"chance_pct": 101}, "The monthly chance of finding work must be above 0% and at most 100%."),
    ({"method": "exponential", "chance_pct": 100}, "The monthly chance of finding work must be less than 100% for continuous time."),
    ({"k": 0}, "The month must be a whole number from 1 to 1,200."),
    ({"k": 1.5}, "The month must be a whole number from 1 to 1,200."),
    ({"k": 1e300}, "The month must be a whole number from 1 to 1,200."),
    ({"k": 1201}, "The month must be a whole number from 1 to 1,200."),
    ({"question": "between", "a": 1, "b": 1e15}, "\"To\" must be a whole number from 1 to 1,200."),
    ({"method": "exponential", "k": -1}, "The number of months must be between 0 and 1,200."),
    ({"method": "exponential", "k": 1e300}, "The number of months must be between 0 and 1,200."),
    ({"method": "exponential", "question": "between", "a": 0, "b": 1e15},
     "\"To\" must be between 0 and 1,200."),
    ({"method": "exponential", "chance_pct": 1e-12}, app.TINY_EXIT_MESSAGE),
    ({"chance_pct": 1e-300}, app.TINY_EXIT_MESSAGE),
    ({"chance_pct": 0.00001}, app.TINY_EXIT_MESSAGE),
])
def test_bad_numbers_in_the_time_scenario_give_one_plain_input_error(overrides, text):
    args = {"scenario": app.TIME, "method": "geometric", "question": "at_least", "chance_pct": EXIT_PCT, "k": 6}
    result = _ask(**{**args, **overrides})
    assert result.headline == f"Input error: {text}"
    assert result.figure is None


@pytest.mark.parametrize("raw, plain", [
    ("n must be a whole number of at least 1 (got 0).", app.WORKERS_MESSAGE),
    ("λ must be at most 10,000 (got 20000).", app.TOO_MANY_MESSAGE),
    ("a must be less than or equal to b (got a = 5, b = 2).", app.FROM_TO_MESSAGE),
    ("The Normal approximation needs 0 < p < 1 (σ = 0 otherwise). Use the exact Binomial.", app.BELL_CHANCE_MESSAGE),
    ("something new", "something new"),
])
def test_calculator_messages_are_mapped_to_plain_sentences(raw, plain):
    assert app.plain_error(raw) == plain


def test_a_method_from_the_other_scenario_falls_back_to_the_scenario_default():
    result = _ask(app.TIME, "binomial", "at_most", chance_pct=EXIT_PCT, k=6)
    assert "Geometric" in result.math
    plt.close(result.figure)


def test_an_unknown_question_is_an_input_error_not_a_crash():
    result = _ask(question="sideways")
    assert result.headline.startswith("Input error: ")
    assert result.figure is None


@pytest.mark.parametrize("kwargs", [
    {"scenario": app.TIME, "method": "geometric", "question": "at_most", "chance_pct": 1e-300, "k": 6},
    {"scenario": app.TIME, "method": "geometric", "question": "at_least", "chance_pct": 1e-300, "k": 1200},
    {"scenario": app.TIME, "method": "exponential", "question": "at_most", "chance_pct": 1e-300, "k": 6},
    {"scenario": app.TIME, "method": "geometric", "question": "between", "chance_pct": 20, "a": 1, "b": 1e15},
    {"scenario": app.JOBS, "method": "poisson", "question": "at_least", "k": 1e300},
    {"scenario": app.JOBS, "method": "normal", "question": "between", "a": 0, "b": 1e15},
    {"scenario": app.JOBS, "method": "binomial", "question": "equal", "k": 1e300},
])
def test_extreme_numbers_never_raise_and_give_an_input_error_or_a_valid_answer(kwargs):
    result = _ask(**kwargs)
    try:
        if result.figure is None:
            assert result.headline.startswith("Input error: ") and "\n" not in result.headline
        else:
            assert result.headline.startswith("## ")
    finally:
        if result.figure is not None:
            plt.close(result.figure)


@pytest.mark.parametrize("error", [OverflowError("Python int too large to convert to C long"),
                                   ZeroDivisionError("float division by zero")])
def test_an_overflow_inside_the_calculator_becomes_a_plain_input_error(monkeypatch, error):
    def overflow(_question):
        raise error

    monkeypatch.setattr(app, "_calculate", overflow)
    result = _ask()
    assert result.headline == f"Input error: {app.TOO_EXTREME_MESSAGE}"
    assert "OverflowError" not in result.headline and "C long" not in result.headline
    assert result.math == "" and result.figure is None


@pytest.mark.parametrize("scenario, method", [(app.JOBS, "normal"), (app.TIME, "exponential")])
def test_density_charts_do_not_call_the_curve_height_a_chance(scenario, method):
    result = _ask_case(scenario, method, "at_most")
    try:
        ylabel = _figure_texts(result.figure)[2]
        assert ylabel == app.CURVE_HEIGHT_LABEL
        assert ylabel != "Chance" and _is_plain(ylabel)
    finally:
        plt.close(result.figure)


@pytest.mark.parametrize("scenario, method", [(app.JOBS, "binomial"), (app.JOBS, "poisson"), (app.TIME, "geometric")])
def test_bar_charts_keep_chance_on_the_y_axis(scenario, method):
    result = _ask_case(scenario, method, "at_most")
    try:
        assert _figure_texts(result.figure)[2] == "Chance"
    finally:
        plt.close(result.figure)
