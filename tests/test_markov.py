"""Tests for markov_labor.markov: estimation, state distribution, regularity, stationarity."""
import numpy as np
import pandas as pd
import pytest

from markov_labor import PROB_TOL, STATES
from markov_labor import data, linalg, markov

P_EXAMPLE = np.array([
    [0.95, 0.02, 0.03],
    [0.25, 0.55, 0.20],
    [0.05, 0.02, 0.93],
])
START_DISTRIBUTIONS = [
    np.array([1.0, 0.0, 0.0]),  # everyone employed
    np.array([0.0, 1.0, 0.0]),  # everyone unemployed
    np.array([1 / 3, 1 / 3, 1 / 3]),  # equal shares
]
LONG_RUN_STEPS = 300
E, U, N = (STATES.index(s) for s in STATES)


@pytest.fixture(scope="module")
def snapshot() -> pd.DataFrame:
    return data.load_snapshot()


@pytest.fixture(scope="module")
def normal_model(snapshot) -> markov.PeriodModel:
    return markov.fit_period(snapshot, data.PERIODS["normal"])


# ---------- Topic 18: transition matrix ----------

def test_estimated_matrix_is_row_normalized_counts():
    counts = np.array([[95.0, 2.0, 3.0], [25.0, 55.0, 20.0], [5.0, 2.0, 93.0]])
    np.testing.assert_allclose(markov.estimate_transition_matrix(counts), P_EXAMPLE)


def test_fitted_periods_give_stochastic_matrices_with_stay_most_likely(snapshot):
    for period in data.PERIODS.values():
        model = markov.fit_period(snapshot, period)
        assert linalg.is_stochastic_matrix(model.P)
        assert model.P[E, E] > 0.9  # most employed people stay employed
        assert model.P[N, N] > 0.9


def test_monthly_matrices_are_all_stochastic(snapshot):
    months, matrices = markov.monthly_transition_matrices(snapshot)
    assert len(months) == matrices.shape[0]
    assert all(linalg.is_stochastic_matrix(m) for m in matrices)


def test_covid_raised_job_loss_probability(snapshot, normal_model):
    covid = markov.fit_period(snapshot, data.PERIODS["covid"])
    assert covid.P[E, U] > normal_model.P[E, U]


# ---------- Topic 19: state distribution ----------

def test_distribution_path_matches_matrix_powers():
    pi0 = np.array([0.6, 0.03, 0.37])
    path = markov.distribution_path(pi0, P_EXAMPLE, steps=12)
    assert path.shape == (13, 3)
    np.testing.assert_allclose(path[0], pi0)
    for t in (1, 5, 12):
        np.testing.assert_allclose(path[t], pi0 @ np.linalg.matrix_power(P_EXAMPLE, t))
    assert all(linalg.is_probability_vector(row) for row in path)


def test_distribution_path_rejects_bad_start():
    with pytest.raises(ValueError, match="probability vector"):
        markov.distribution_path(np.array([0.5, 0.6, 0.0]), P_EXAMPLE, steps=3)


def test_unemployment_rate_from_shares():
    assert markov.unemployment_rate(np.array([0.57, 0.03, 0.40])) == pytest.approx(0.05)


def test_forecast_starts_at_the_real_value(snapshot, normal_model):
    table = markov.forecast_vs_actual(snapshot, normal_model.P, "2020-02-01", "2021-12-01")
    assert list(table.columns) == ["predicted_rate", "actual_rate"]
    first = table.iloc[0]
    assert first.predicted_rate == pytest.approx(first.actual_rate)
    # COVID: reality jumped far above what normal-years rules predict.
    assert table.loc["2020-04-01", "actual_rate"] > 2 * table.loc["2020-04-01", "predicted_rate"]


# ---------- Topic 20: regularity and stationary distribution ----------

def test_regular_chain_detection():
    assert markov.regularity(P_EXAMPLE) == (True, 1)
    zero_but_regular = np.array([[0.0, 1.0], [0.5, 0.5]])
    assert markov.regularity(zero_but_regular) == (True, 2)
    periodic = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert markov.regularity(periodic)[0] is False


def test_two_stationary_methods_agree_and_are_fixed_points(normal_model):
    by_eig = markov.stationary_by_eigenvector(normal_model.P)
    by_solve = markov.stationary_by_linear_system(normal_model.P)
    np.testing.assert_allclose(by_eig, by_solve, atol=1e-10)
    np.testing.assert_allclose(by_eig @ normal_model.P, by_eig, atol=1e-12)
    assert linalg.is_probability_vector(by_eig)


def test_any_start_converges_to_the_same_stationary_distribution(normal_model):
    pi = normal_model.stationary
    for pi0 in START_DISTRIBUTIONS:
        final = markov.distribution_path(pi0, normal_model.P, LONG_RUN_STEPS)[-1]
        np.testing.assert_allclose(final, pi, atol=1e-8)


def test_distance_to_stationary_shrinks_like_second_eigenvalue():
    pi = markov.stationary_by_eigenvector(P_EXAMPLE)
    distances = markov.distance_to_stationary(START_DISTRIBUTIONS[0], P_EXAMPLE, 80)
    assert distances[0] > distances[10] > distances[40]
    ratio = distances[60] / distances[59]
    assert ratio == pytest.approx(markov.second_eigenvalue_modulus(P_EXAMPLE), rel=1e-3)
    assert np.isclose(distances[0], 0.5 * np.abs(START_DISTRIBUTIONS[0] - pi).sum())


def test_mixing_time_is_the_first_step_below_threshold():
    threshold = 0.01
    t = markov.mixing_time(P_EXAMPLE, threshold)
    worst = [markov.distance_to_stationary(np.eye(3)[i], P_EXAMPLE, t) for i in range(3)]
    assert max(d[t] for d in worst) < threshold
    assert max(d[t - 1] for d in worst) >= threshold


def test_normal_years_long_run_unemployment_rate_is_realistic(normal_model):
    assert 0.03 < markov.unemployment_rate(normal_model.stationary) < 0.09


# ---------- sensitivity ----------

def test_perturb_keeps_rows_valid_and_moves_mass_from_the_diagonal():
    bumped = markov.perturb_transition(P_EXAMPLE, "E", "U", 1.2)
    assert linalg.is_stochastic_matrix(bumped)
    assert bumped[E, U] == pytest.approx(P_EXAMPLE[E, U] * 1.2)
    assert bumped[E, E] == pytest.approx(P_EXAMPLE[E, E] - P_EXAMPLE[E, U] * 0.2)
    np.testing.assert_array_equal(bumped[1:], P_EXAMPLE[1:])
    np.testing.assert_allclose(markov.perturb_transition(P_EXAMPLE, "E", "U", 1.0), P_EXAMPLE)


def test_perturb_rejects_impossible_change():
    with pytest.raises(ValueError, match="negative"):
        markov.perturb_transition(P_EXAMPLE, "U", "E", 4.0)
    with pytest.raises(ValueError, match="diagonal"):
        markov.perturb_transition(P_EXAMPLE, "E", "E", 1.1)


def test_more_job_loss_means_more_long_run_unemployment():
    table = markov.sensitivity_table(P_EXAMPLE, "E", "U", [0.8, 0.9, 1.0, 1.1, 1.2])
    assert list(table["factor"]) == [0.8, 0.9, 1.0, 1.1, 1.2]
    assert table["pi_U"].is_monotonic_increasing
    assert table["unemployment_rate"].is_monotonic_increasing
    np.testing.assert_allclose(table[["pi_E", "pi_U", "pi_N"]].sum(axis=1), 1.0, atol=PROB_TOL)
