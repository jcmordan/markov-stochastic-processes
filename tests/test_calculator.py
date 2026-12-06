"""The probability calculator: textbook values, project parity, validation messages."""
import math

import pytest
from scipy import stats

from markov_labor import PROB_TOL
from markov_labor import calculator as calc
from markov_labor import inference as inf

# Project-like inputs: n = 1,000 workers, q = P(E -> U) in normal years (about 1.4 %).
N_PROJECT, Q_PROJECT, K_PROJECT = 1_000, 0.0141, 20


def _binomial(query: str, **kw) -> calc.CalculatorResult:
    return calc.calculate("binomial", query, n=10, p=0.5, **kw)


# ---------------------------------------------------------------------------
# Binomial
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("query, args, expected", [
    ("equal", {"k": 5}, 252 / 1024),
    ("at_most", {"k": 3}, 176 / 1024),
    ("between", {"a": 2, "b": 4}, 375 / 1024),
    ("at_least", {"k": 8}, 56 / 1024),
])
def test_binomial_matches_the_textbook_values(query, args, expected):
    assert _binomial(query, **args).probability == pytest.approx(expected, abs=PROB_TOL)


def test_binomial_reports_mean_and_variance():
    result = _binomial("equal", k=5)
    assert result.mean == pytest.approx(5.0)
    assert result.variance == pytest.approx(2.5)


def test_binomial_formula_shows_the_plugged_in_numbers():
    formula = _binomial("equal", k=5).formula
    assert "P(X = 5)" in formula and "C(10, 5)" in formula and "0.5" in formula and "0.2461" in formula


def test_binomial_k_above_n_is_a_valid_zero():
    assert _binomial("equal", k=11).probability == 0.0
    assert _binomial("at_least", k=11).probability == 0.0
    assert _binomial("at_most", k=11).probability == pytest.approx(1.0, abs=PROB_TOL)


# ---------------------------------------------------------------------------
# Poisson
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("query, args, expected", [
    ("equal", {"k": 0}, math.exp(-2)),
    ("at_most", {"k": 1}, 3 * math.exp(-2)),
    ("at_least", {"k": 1}, 1 - math.exp(-2)),
    ("between", {"a": 1, "b": 2}, 2 * math.exp(-2) + 2 * math.exp(-2)),
])
def test_poisson_matches_the_textbook_values(query, args, expected):
    result = calc.calculate("poisson", query, rate=2.0, **args)
    assert result.probability == pytest.approx(expected, abs=PROB_TOL)
    assert result.mean == pytest.approx(2.0) and result.variance == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# Normal approximation
# ---------------------------------------------------------------------------

def _normal(query: str, **kw) -> calc.CalculatorResult:
    return calc.calculate("normal", query, n=100, p=0.5, **kw)


@pytest.mark.parametrize("query, args, expected", [
    ("at_least", {"k": 60}, 0.028717),
    ("at_most", {"k": 40}, 0.028717),
    ("between", {"a": 45, "b": 55}, 0.728668),
])
def test_normal_approximation_matches_the_class_table(query, args, expected):
    result = _normal(query, **args)
    assert result.probability == pytest.approx(expected, abs=1e-5)
    assert result.mean == pytest.approx(50.0) and result.variance == pytest.approx(25.0)


def test_normal_approximation_shows_z_with_continuity_correction_and_exact_binomial():
    result = _normal("at_least", k=60)
    assert "59.5" in result.formula and "1.9" in result.formula
    exact = calc.calculate("binomial", "at_least", n=100, p=0.5, k=60).probability
    assert result.exact_binomial == pytest.approx(exact, abs=PROB_TOL)
    assert result.warning is None


def test_normal_approximation_equal_uses_half_unit_each_side():
    result = _normal("equal", k=50)
    assert result.probability == pytest.approx(0.07966, abs=1e-4)  # Phi(0.1) - Phi(-0.1)
    assert result.exact_binomial == pytest.approx(0.0795892, abs=1e-6)


def _z(bound: float, n: int, p: float) -> float:
    """Z for a continuity-corrected bound, from the class formula (independent of the calculator)."""
    return (bound - n * p) / math.sqrt(n * p * (1 - p))


@pytest.mark.parametrize("query, args, z_low, z_high, text", [
    ("at_most", {"k": 10}, None, _z(10.5, 1000, 0.0141), "Z = (10.5 − 14.10) / 3.73 = -0.97"),
    ("equal", {"k": 14}, _z(13.5, 1000, 0.0141), _z(14.5, 1000, 0.0141), "Z = (13.5 − 14.10) / 3.73 = -0.16"),
    ("between", {"a": 10, "b": 20}, _z(9.5, 1000, 0.0141), _z(20.5, 1000, 0.0141),
     "Z = (20.5 − 14.10) / 3.73 = 1.72"),
])
def test_normal_approximation_is_correct_when_the_curve_is_asymmetric(query, args, z_low, z_high, text):
    result = calc.calculate("normal", query, n=N_PROJECT, p=Q_PROJECT, **args)
    low = 0.0 if z_low is None else stats.norm.cdf(z_low)
    assert result.probability == pytest.approx(stats.norm.cdf(z_high) - low, abs=PROB_TOL)
    assert text in result.formula


@pytest.mark.parametrize("n, p, k", [(100, 0.5, 100), (N_PROJECT, Q_PROJECT, 100)])
def test_normal_upper_tail_keeps_its_digits_far_from_the_mean(n, p, k):
    z = _z(k - 0.5, n, p)
    assert z > 9
    result = calc.calculate("normal", "at_least", n=n, p=p, k=k)
    assert result.probability > 0
    assert result.probability == pytest.approx(stats.norm.sf(z), rel=1e-9)


def test_normal_equal_and_between_far_in_the_upper_tail_are_not_zero():
    n, p = N_PROJECT, Q_PROJECT
    equal = calc.calculate("normal", "equal", n=n, p=p, k=100)
    assert equal.probability > 0
    assert equal.probability == pytest.approx(stats.norm.sf(_z(99.5, n, p)) - stats.norm.sf(_z(100.5, n, p)),
                                              rel=1e-6)
    between = calc.calculate("normal", "between", n=n, p=p, a=95, b=100)
    assert between.probability > 0
    assert between.probability == pytest.approx(stats.norm.sf(_z(94.5, n, p)) - stats.norm.sf(_z(100.5, n, p)),
                                                rel=1e-6)


def test_normal_approximation_warns_when_nq_is_below_five():
    result = calc.calculate("normal", "at_least", n=100, p=0.02, k=3)
    assert result.warning == "Class rule: the Normal approximation is reliable when nq >= 5 and nq' >= 5."


# ---------------------------------------------------------------------------
# Geometric and Exponential
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("query, args, expected", [
    ("equal", {"k": 3}, 0.125),
    ("at_most", {"k": 3}, 0.875),
    ("at_least", {"k": 3}, 0.25),
    ("between", {"a": 2, "b": 3}, 0.375),
])
def test_geometric_matches_the_textbook_values(query, args, expected):
    result = calc.calculate("geometric", query, p=0.5, **args)
    assert result.probability == pytest.approx(expected, abs=PROB_TOL)
    assert result.mean == pytest.approx(2.0) and result.variance == pytest.approx(2.0)


@pytest.mark.parametrize("query, args, expected", [
    ("at_most", {"k": 1.0}, 1 - math.exp(-1)),
    ("at_least", {"k": 1.0}, math.exp(-1)),
    ("between", {"a": 1.0, "b": 2.0}, math.exp(-1) - math.exp(-2)),
])
def test_exponential_matches_the_textbook_values(query, args, expected):
    result = calc.calculate("exponential", query, rate=1.0, **args)
    assert result.probability == pytest.approx(expected, abs=PROB_TOL)
    assert result.mean == pytest.approx(1.0) and result.variance == pytest.approx(1.0)


def test_exponential_variance_is_one_over_lambda_squared():
    assert calc.calculate("exponential", "at_most", rate=0.5, k=1).variance == pytest.approx(4.0)


def test_exponential_single_point_is_zero_with_a_note():
    result = calc.calculate("exponential", "equal", rate=1.0, k=2.0)
    assert result.probability == 0.0
    assert result.note == "a continuous variable has probability 0 at a single point"


def test_exponential_formula_shows_the_numbers():
    formula = calc.calculate("exponential", "at_most", rate=0.25, k=6).formula
    assert "P(T ≤ 6)" in formula and "0.25" in formula and "0.7769" in formula


# ---------------------------------------------------------------------------
# Output text, region and chart data
# ---------------------------------------------------------------------------

def test_probability_text_never_rounds_a_tiny_value_to_zero():
    assert calc.format_probability(3.2e-9) == "3.2e-09 (3.2e-07 %)"
    assert calc.format_probability(0.12341) == "0.1234 (12.34 %)"


@pytest.mark.parametrize("query, args, low, high", [
    ("equal", {"k": 5}, 5, 5),
    ("at_most", {"k": 3}, 0, 3),
    ("at_least", {"k": 8}, 8, math.inf),
    ("between", {"a": 2, "b": 4}, 2, 4),
])
def test_binomial_region_is_the_asked_interval(query, args, low, high):
    result = _binomial(query, **args)
    assert (result.region_low, result.region_high) == (low, high)
    assert result.kind == "discrete"
    assert len(result.chart_x) == len(result.chart_y) > 0


def test_chart_range_stays_small_for_a_thousand_workers_and_keeps_the_region():
    result = calc.calculate("binomial", "between", n=N_PROJECT, p=Q_PROJECT, a=10, b=20)
    assert len(result.chart_x) < 100
    assert result.chart_x[0] <= 10 and result.chart_x[-1] >= 20


def test_continuous_charts_cover_the_region():
    result = calc.calculate("exponential", "at_least", rate=0.25, k=30)
    assert result.kind == "continuous" and result.chart_x[-1] >= 30


@pytest.mark.parametrize("distribution, query, kwargs, points", [
    ("binomial", "equal", {"n": 100_000, "p": 0.5, "k": 100_000}, (100_000,)),
    ("binomial", "equal", {"n": 100_000, "p": 0.5, "k": 50_013}, (50_013,)),
    ("geometric", "at_least", {"p": 0.5, "k": 10 ** 9}, (10 ** 9,)),
    ("poisson", "between", {"rate": 10_000.0, "a": 10_001, "b": 10_333}, (10_001, 10_333)),
])
def test_thinned_chart_always_contains_the_asked_points(distribution, query, kwargs, points):
    result = calc.calculate(distribution, query, **kwargs)
    assert len(result.chart_x) <= calc.MAX_CHART_POINTS + len(points)
    for point in points:
        assert point in result.chart_x
    assert any(result.region_low <= x <= result.region_high for x in result.chart_x)


# ---------------------------------------------------------------------------
# Parity with inference.py at project-like inputs
# ---------------------------------------------------------------------------

def test_binomial_matches_inference_at_project_values():
    result = calc.calculate("binomial", "at_least", n=N_PROJECT, p=Q_PROJECT, k=K_PROJECT)
    assert result.probability == pytest.approx(
        inf.binomial_at_least(K_PROJECT, N_PROJECT, Q_PROJECT), abs=PROB_TOL)


def test_poisson_matches_inference_at_project_values():
    rate = N_PROJECT * Q_PROJECT
    result = calc.calculate("poisson", "at_least", rate=rate, k=K_PROJECT)
    assert result.probability == pytest.approx(inf.poisson_at_least(K_PROJECT, rate), abs=PROB_TOL)


def test_normal_matches_inference_at_project_values():
    result = calc.calculate("normal", "at_least", n=N_PROJECT, p=Q_PROJECT, k=K_PROJECT)
    reference = inf.normal_approx_binomial(K_PROJECT, None, N_PROJECT, Q_PROJECT)
    assert result.probability == pytest.approx(reference.probability, abs=PROB_TOL)
    assert result.exact_binomial == pytest.approx(
        inf.binomial_at_least(K_PROJECT, N_PROJECT, Q_PROJECT), abs=PROB_TOL)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("distribution, kwargs, message", [
    ("binomial", {"n": 0, "k": 1}, "n must be a whole number of at least 1 (got 0)."),
    ("binomial", {"n": 2.5, "k": 1}, "n must be a whole number of at least 1 (got 2.5)."),
    ("binomial", {"n": 100_001, "k": 1}, "n must be at most 100,000 (got 100001)."),
    ("binomial", {"n": 10, "p": 1.5, "k": 1}, "p must be between 0 and 1 (got 1.5)."),
    ("normal", {"n": 10, "p": -0.1, "k": 1}, "p must be between 0 and 1 (got -0.1)."),
    ("geometric", {"p": 0.0, "k": 1}, "p must be greater than 0 and at most 1 (got 0.0)."),
    ("geometric", {"p": 1.2, "k": 1}, "p must be greater than 0 and at most 1 (got 1.2)."),
    ("poisson", {"rate": 0.0, "k": 1}, "λ must be greater than 0 (got 0.0)."),
    ("exponential", {"rate": -1.0, "k": 1}, "λ must be greater than 0 (got -1.0)."),
    ("poisson", {"rate": 10_001.0, "k": 1}, "λ must be at most 10,000 (got 10001.0)."),
    ("binomial", {"n": 10, "p": 0.5, "k": -1}, "k must be a whole number of at least 0 (got -1)."),
    ("binomial", {"n": 10, "p": 0.5, "k": 1.5}, "k must be a whole number of at least 0 (got 1.5)."),
    ("geometric", {"p": 0.5, "k": 0}, "k must be a whole number of at least 1 (got 0)."),
    ("exponential", {"rate": 1.0, "k": -0.5}, "x must be 0 or more (got -0.5)."),
    ("normal", {"n": 10, "p": 0.0, "k": 1},
     "The Normal approximation needs 0 < p < 1 (σ = 0 otherwise). Use the exact Binomial."),
    ("normal", {"n": 10, "p": 1.0, "k": 1},
     "The Normal approximation needs 0 < p < 1 (σ = 0 otherwise). Use the exact Binomial."),
])
def test_bad_input_raises_the_plain_message(distribution, kwargs, message):
    with pytest.raises(ValueError) as error:
        calc.calculate(distribution, "at_least", **kwargs)
    assert str(error.value) == message


def test_exponential_rate_too_small_for_its_variance_gets_a_plain_message():
    with pytest.raises(ValueError) as error:
        calc.calculate("exponential", "at_least", rate=1e-200, k=1)
    assert str(error.value) == "λ must be at least 1e-09 (got 1e-200)."


@pytest.mark.parametrize("distribution, kwargs", [
    ("binomial", {"n": True, "p": 0.5, "k": 1}),
    ("binomial", {"n": 10, "p": True, "k": 1}),
    ("binomial", {"n": 10, "p": 0.5, "k": True}),
    ("binomial", {"n": math.nan, "p": 0.5, "k": 1}),
    ("binomial", {"n": 10, "p": math.nan, "k": 1}),
    ("poisson", {"rate": math.nan, "k": 1}),
    ("poisson", {"rate": 1.0, "k": math.nan}),
    ("geometric", {"p": math.nan, "k": 1}),
    ("exponential", {"rate": math.inf, "k": 1.0}),
    ("exponential", {"rate": 1.0, "k": math.inf}),
    ("exponential", {"rate": 1.0, "k": math.nan}),
])
def test_booleans_and_non_finite_numbers_are_rejected(distribution, kwargs):
    with pytest.raises(ValueError) as error:
        calc.calculate(distribution, "at_least", **kwargs)
    assert "finite number" in str(error.value)


def test_between_with_a_equal_to_b_is_the_single_point():
    between = _binomial("between", a=5, b=5)
    assert between.probability == pytest.approx(_binomial("equal", k=5).probability, abs=PROB_TOL)
    assert (between.region_low, between.region_high) == (5, 5)


def test_between_needs_a_not_above_b():
    with pytest.raises(ValueError) as error:
        calc.calculate("binomial", "between", n=10, p=0.5, a=5, b=2)
    assert str(error.value) == "a must be less than or equal to b (got a = 5, b = 2)."


def test_unknown_distribution_or_query_is_rejected():
    with pytest.raises(ValueError):
        calc.calculate("cauchy", "equal")
    with pytest.raises(ValueError):
        calc.calculate("binomial", "median", n=10, p=0.5)
