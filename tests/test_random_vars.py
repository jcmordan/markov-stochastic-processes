"""Tests for markov_labor.random_vars: PMF, E, Var, joint, independence, g(X), Geometric, Exponential, CDF."""
import numpy as np
import pytest

from markov_labor import PROB_TOL, SEED, STATES
from markov_labor import random_vars as rv

PI = np.array([0.6, 0.04, 0.36])
P_EXAMPLE = np.array([
    [0.95, 0.02, 0.03],
    [0.25, 0.55, 0.20],
    [0.05, 0.02, 0.93],
])
EXIT_P = 0.45  # P(U->E) + P(U->N) in P_EXAMPLE
BENEFIT = 2000.0


# ---------- Topics 1-4 ----------

def test_pmf_table_lists_each_state_with_its_probability():
    table = rv.pmf_table(PI)
    assert list(table["state"]) == list(STATES)
    assert table["probability"].sum() == pytest.approx(1.0)


def test_pmf_table_rejects_invalid_probabilities():
    with pytest.raises(ValueError):
        rv.pmf_table([0.5, 0.6, 0.1])


def test_expectation_and_variance_of_income():
    values = rv.income_values()
    assert list(values) == [5000.0, 2000.0, 0.0]
    mean = rv.expectation(values, PI)
    assert mean == pytest.approx(5000 * 0.6 + 2000 * 0.04)
    var = rv.variance(values, PI)
    assert var == pytest.approx(np.sum(PI * (values - mean) ** 2))
    assert rv.standard_deviation(values, PI) == pytest.approx(np.sqrt(var))


def test_bernoulli_indicator_of_unemployment():
    ind = rv.indicator_values("U")
    assert list(ind) == [0.0, 1.0, 0.0]
    assert rv.expectation(ind, PI) == pytest.approx(0.04)
    assert rv.variance(ind, PI) == pytest.approx(0.04 * 0.96)


def test_variance_is_never_negative_and_zero_for_a_constant():
    assert rv.variance([7.0, 7.0, 7.0], PI) == pytest.approx(0.0)


# ---------- Topic 3a: fair game ----------

def test_fair_premium_gives_zero_expected_gain():
    q = 0.0135
    payout = 4300.0
    fair = rv.fair_premium(q, payout)
    assert fair == pytest.approx(q * payout)
    assert rv.expected_gain(q, payout, fair) == pytest.approx(0.0)
    assert rv.expected_gain(q, payout, fair * 1.3) < 0  # insurer has the edge


# ---------- Topic 5: joint distribution ----------

def test_joint_from_counts_sums_to_one_and_has_marginals():
    counts = np.array([[95.0, 2.0, 3.0], [25.0, 55.0, 20.0], [5.0, 2.0, 93.0]])
    joint = rv.joint_from_counts(counts)
    assert joint.sum() == pytest.approx(1.0)
    row, col = rv.marginals(joint)
    np.testing.assert_allclose(row, counts.sum(axis=1) / counts.sum())
    np.testing.assert_allclose(col, counts.sum(axis=0) / counts.sum())


def test_joint_from_markov_has_pi_as_row_marginal():
    joint = rv.joint_from_markov(PI, P_EXAMPLE)
    row, col = rv.marginals(joint)
    np.testing.assert_allclose(row, PI)
    np.testing.assert_allclose(col, PI @ P_EXAMPLE)


# ---------- Topic 6: independence ----------

def test_independent_joint_equals_product_of_marginals():
    a, b = np.array([0.2, 0.8]), np.array([0.5, 0.3, 0.2])
    joint = np.outer(a, b)
    assert rv.max_independence_gap(joint) == pytest.approx(0.0, abs=PROB_TOL)


def test_labor_transitions_are_not_independent():
    joint = rv.joint_from_markov(PI, P_EXAMPLE)
    assert rv.max_independence_gap(joint) > 0.1


def test_chi_square_detects_dependence_and_accepts_independence():
    rng = np.random.default_rng(SEED)
    dependent = rv.sample_joint_counts(rv.joint_from_markov(PI, P_EXAMPLE), 1000, rng)
    result = rv.chi_square_independence(dependent)
    assert result.p_value < 0.001
    assert 0.5 < result.cramers_v <= 1.0

    independent = rv.sample_joint_counts(np.outer([0.5, 0.5], [0.3, 0.7]), 1000, rng)
    assert rv.chi_square_independence(independent).p_value > 0.01


def test_zero_covariance_does_not_mean_independent():
    example = rv.zero_covariance_example()
    assert example.covariance == pytest.approx(0.0, abs=PROB_TOL)
    assert rv.max_independence_gap(example.joint) > 0.1


# ---------- Topics 7-9: g(X), Geometric, Exponential ----------

def test_exit_probability_from_unemployment():
    assert rv.exit_probability(P_EXAMPLE) == pytest.approx(EXIT_P)


def test_geometric_pmf_mean_variance():
    k = np.arange(1, 400)
    pmf = rv.geometric_pmf(k, EXIT_P)
    assert pmf.sum() == pytest.approx(1.0)
    assert np.sum(k * pmf) == pytest.approx(rv.geometric_mean(EXIT_P))
    assert rv.geometric_mean(EXIT_P) == pytest.approx(1 / EXIT_P)
    assert rv.geometric_variance(EXIT_P) == pytest.approx((1 - EXIT_P) / EXIT_P ** 2)


def test_geometric_cdf_is_cumulative_pmf():
    k = np.arange(1, 20)
    np.testing.assert_allclose(rv.geometric_cdf(k, EXIT_P), np.cumsum(rv.geometric_pmf(k, EXIT_P)))


def test_exponential_matches_geometric_at_whole_months():
    rate = rv.exponential_rate(EXIT_P)
    k = np.arange(0, 15)
    np.testing.assert_allclose(rv.exponential_cdf(k, rate), rv.geometric_cdf(k, EXIT_P))
    assert rv.exponential_mean(rate) == pytest.approx(1 / rate)
    assert rv.exponential_mean(rate) < rv.geometric_mean(EXIT_P)


def test_exponential_pdf_integrates_to_one():
    rate = rv.exponential_rate(EXIT_P)
    x = np.linspace(0, 60, 60_001)
    assert np.trapezoid(rv.exponential_pdf(x, rate), x) == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.5])
def test_geometric_rejects_bad_probability(bad):
    with pytest.raises(ValueError):
        rv.geometric_mean(bad)


@pytest.mark.parametrize("cap", [1, 3, 6, 12])
def test_capped_benefit_formula_equals_direct_sum(cap):
    k = np.arange(1, 600)
    direct = np.sum(rv.geometric_pmf(k, EXIT_P) * BENEFIT * np.minimum(k, cap))
    assert rv.expected_capped_benefit(EXIT_P, cap, BENEFIT) == pytest.approx(direct)


@pytest.mark.parametrize("cap", [1, 2, 3, 6, 12])
def test_jensen_average_of_capped_benefit_is_at_most_benefit_of_average(cap):
    e_of_g = rv.expected_capped_benefit(EXIT_P, cap, BENEFIT)
    g_of_e = rv.capped_benefit(rv.geometric_mean(EXIT_P), cap, BENEFIT)
    assert e_of_g <= g_of_e + PROB_TOL


def test_months_to_weeks():
    assert rv.months_to_weeks(12) == pytest.approx(52.0)


# ---------- Topic 10: CDF ----------

def test_step_cdf_goes_from_zero_to_one():
    values = np.array([0.0, 2000.0, 5000.0])
    probs = np.array([0.36, 0.04, 0.6])
    x = np.array([-1.0, 0.0, 1999.0, 2000.0, 4999.0, 5000.0, 9999.0])
    np.testing.assert_allclose(rv.step_cdf(x, values, probs), [0, 0.36, 0.36, 0.40, 0.40, 1.0, 1.0])


def test_empirical_cdf_of_samples():
    x, F = rv.empirical_cdf(np.array([3.0, 1.0, 2.0, 2.0]))
    np.testing.assert_allclose(x, [1.0, 2.0, 3.0])
    np.testing.assert_allclose(F, [0.25, 0.75, 1.0])
