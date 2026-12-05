"""Tests for markov_labor.inference: the class methods (EST-8515 notes).

Every expected value below is a worked example from the class notes
("Introducción a las Distribuciones de Probabilidades..." and
"Prueba de Hipótesis - Distribución Chi Cuadrada 2026"), so the code must give the teacher's numbers.
"""
import numpy as np
import pytest

from markov_labor import inference as inf


# ---------- Hypothesis tests: Z for a mean (4 steps) ----------

def test_z_test_two_tails_computers_case_does_not_reject():
    # Caso I: H0 mu = 2,100; n = 64, mean 2,251, s = 812, alpha = 5% -> Z = 1.49 < 1.96
    result = inf.z_test_mean(2251, 2100, 812, 64, alpha=0.05, tail="two")
    assert result.statistic == pytest.approx(1.49, abs=0.01)
    assert result.critical == pytest.approx(1.96, abs=0.01)
    assert not result.reject


def test_z_test_right_tail_baskin_robbins_case_rejects():
    # Caso I (cola derecha): H0 mu <= 10.4; n = 50, mean 12.5, s = 0.66, alpha = 4% -> Z = 22.5 > 1.75
    result = inf.z_test_mean(12.5, 10.4, 0.66, 50, alpha=0.04, tail="right")
    assert result.statistic == pytest.approx(22.5, abs=0.05)
    assert result.critical == pytest.approx(1.75, abs=0.01)
    assert result.reject


def test_z_test_p_value_sony_case():
    # Valor P, Caso I: Z = 0.91, P = 0.1814 (table) -> do not reject at 1%
    result = inf.z_test_mean(297e6, 283e6, 97e6, 40, alpha=0.01, tail="right")
    assert result.statistic == pytest.approx(0.91, abs=0.01)
    assert result.p_value == pytest.approx(0.1814, abs=0.002)
    assert not result.reject


def test_z_test_two_tailed_p_value_taxes_case():
    # Valor P, Caso II: Z = -1.20, P = 2 x 0.1151 = 0.2302
    result = inf.z_test_mean(785.10, 800.0, 277.70, 500, alpha=0.05, tail="two")
    assert result.statistic == pytest.approx(-1.20, abs=0.01)
    assert result.p_value == pytest.approx(0.2302, abs=0.001)
    assert not result.reject


def test_z_test_left_tail_rejects_small_values():
    result = inf.z_test_mean(9.0, 10.0, 1.0, 100, alpha=0.05, tail="left")
    assert result.critical == pytest.approx(-1.645, abs=0.001)
    assert result.reject


def test_z_test_rejects_bad_inputs():
    with pytest.raises(ValueError):
        inf.z_test_mean(1.0, 1.0, 0.0, 10)
    with pytest.raises(ValueError):
        inf.z_test_mean(1.0, 1.0, 1.0, 0)
    with pytest.raises(ValueError):
        inf.z_test_mean(1.0, 1.0, 1.0, 10, alpha=1.5)
    with pytest.raises(ValueError):
        inf.z_test_mean(1.0, 1.0, 1.0, 10, tail="both")


def test_z_test_proportion_uses_binomial_standard_error():
    result = inf.z_test_proportion(0.55, 0.50, 400, alpha=0.05, tail="two")
    assert result.statistic == pytest.approx(0.05 / np.sqrt(0.25 / 400))
    assert result.reject


def test_z_test_proportion_rejects_p0_outside_zero_one():
    with pytest.raises(ValueError):
        inf.z_test_proportion(0.5, 1.0, 100)


# ---------- Chi-square ----------

def test_chi_square_critical_values_from_table_h():
    # Caso I: 9 degrees of freedom, 0.025 in each tail -> 2.700 and 19.023
    assert inf.chi_square_critical(9, 0.025, side="right") == pytest.approx(19.023, abs=0.001)
    assert inf.chi_square_critical(9, 0.025, side="left") == pytest.approx(2.700, abs=0.001)


def test_variance_interval_pepin_cookies_case():
    # Caso I: n = 12, s = 0.109, 95% -> 0.006 < var < 0.034 and 0.077 < sigma < 0.185
    ci = inf.variance_confidence_interval(0.109, 12, confidence=0.95)
    assert (ci.chi_left, ci.chi_right) == (pytest.approx(3.816, abs=0.001), pytest.approx(21.920, abs=0.001))
    assert (ci.var_low, ci.var_high) == (pytest.approx(0.006, abs=0.0005), pytest.approx(0.034, abs=0.0005))
    assert (ci.sd_low, ci.sd_high) == (pytest.approx(0.077, abs=0.001), pytest.approx(0.185, abs=0.001))
    assert ci.dof == 11


def test_variance_interval_antifreeze_case():
    # Caso II: n = 18, s = 55.38, 99% -> 38.21 < sigma < 95.6
    ci = inf.variance_confidence_interval(55.38, 18, confidence=0.99)
    assert ci.sd_low == pytest.approx(38.21, abs=0.01)
    assert ci.sd_high == pytest.approx(95.6, abs=0.1)  # the notes cut 95.66 to one decimal
    assert ci.contains_sd(50.0) and not ci.contains_sd(30.0)


def test_variance_interval_rejects_bad_inputs():
    with pytest.raises(ValueError):
        inf.variance_confidence_interval(1.0, 1)
    with pytest.raises(ValueError):
        inf.variance_confidence_interval(-1.0, 10)
    with pytest.raises(ValueError):
        inf.variance_confidence_interval(1.0, 10, confidence=1.0)


def test_chi_square_independence_test_in_four_steps():
    counts = np.array([[90, 10], [10, 90]])
    result = inf.chi_square_independence_test(counts, alpha=0.05)
    assert result.critical == pytest.approx(3.841, abs=0.001)  # 1 degree of freedom
    assert result.statistic > result.critical
    assert result.reject and result.p_value < 0.05


# ---------- Descriptive statistics ----------

def test_sample_variance_divides_by_n_minus_one():
    assert inf.sample_variance([1.0, 2.0, 3.0, 4.0]) == pytest.approx(5.0 / 3.0)


def test_coefficient_of_variation_is_a_percentage():
    assert inf.coefficient_of_variation(50.0, 5.0) == pytest.approx(10.0)
    with pytest.raises(ValueError):
        inf.coefficient_of_variation(0.0, 1.0)


# ---------- Bayes ----------

def test_bayes_two_machines_case():
    # Machine A makes 60% (2% defective), B makes 40% (4% defective). P(A | defective) = 0.4286
    prior = np.array([0.6, 0.4])
    likelihood = np.array([[0.98, 0.02], [0.96, 0.04]])  # rows: machine; columns: good, defective
    posterior = inf.bayes_posterior(prior, likelihood, observed=1)
    assert posterior == pytest.approx([0.4286, 0.5714], abs=1e-4)
    assert posterior.sum() == pytest.approx(1.0)


def test_bayes_rejects_impossible_observation():
    with pytest.raises(ValueError):
        inf.bayes_posterior(np.array([1.0, 0.0]), np.array([[1.0, 0.0], [0.0, 1.0]]), observed=1)


# ---------- Binomial, Poisson, Normal approximation ----------

def test_binomial_pmf_military_base_case():
    # Caso I: n = 10, pi = 0.20, P(x = 8) = 0.00007373
    assert inf.binomial_pmf(8, 10, 0.20) == pytest.approx(0.00007373, abs=1e-8)


def test_binomial_mean_and_variance():
    assert inf.binomial_mean(15, 0.4) == pytest.approx(6.0)
    assert inf.binomial_variance(15, 0.4) == pytest.approx(3.6)


def test_binomial_at_least_is_one_minus_cumulative():
    assert inf.binomial_at_least(1, 10, 0.2) == pytest.approx(1 - 0.8 ** 10)
    assert inf.binomial_at_least(0, 10, 0.2) == pytest.approx(1.0)


def test_poisson_calls_case():
    # Caso I: 2 calls per minute, P(x = 0) = 0.1353, P(x >= 1) = 0.8647
    assert inf.poisson_pmf(0, 2.0) == pytest.approx(0.1353, abs=1e-4)
    assert inf.poisson_at_least(1, 2.0) == pytest.approx(0.8647, abs=1e-4)


def test_normal_approximation_with_continuity_correction_union_case():
    # Caso XI: n = 15, p = 0.40, P(X = 10): Z from (9.5 - 6)/1.897 = 1.85 to (10.5 - 6)/1.897 = 2.37
    approx = inf.normal_approx_binomial(10, 10, 15, 0.40)
    assert approx.z_low == pytest.approx(1.85, abs=0.01)
    assert approx.z_high == pytest.approx(2.37, abs=0.01)
    assert approx.probability == pytest.approx(0.0233, abs=5e-4)


def test_normal_approximation_open_upper_end():
    approx = inf.normal_approx_binomial(20, None, 1000, 0.0135)
    assert approx.z_high == np.inf
    assert 0.0 < approx.probability < 0.1


def test_binomial_inputs_are_checked():
    with pytest.raises(ValueError):
        inf.binomial_pmf(1, 10, 1.5)
    with pytest.raises(ValueError):
        inf.binomial_mean(0, 0.5)
    with pytest.raises(ValueError):
        inf.poisson_pmf(1, -1.0)
