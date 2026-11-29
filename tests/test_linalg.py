"""Tests for markov_labor.linalg: validators, manual matrix multiplication, powers, eigenvalues."""
import numpy as np
import pytest

from markov_labor import PROB_TOL, SEED
from markov_labor import linalg

P_EXAMPLE = np.array([
    [0.95, 0.02, 0.03],
    [0.25, 0.55, 0.20],
    [0.05, 0.02, 0.93],
])


# ---------- Topic 17: probability vectors and stochastic matrices ----------

def test_probability_vector_accepts_valid_and_tiny_rounding():
    assert linalg.is_probability_vector([0.6, 0.03, 0.37])
    assert linalg.is_probability_vector([1 / 3, 1 / 3, 1 / 3])
    assert linalg.is_probability_vector([0.5, 0.5 + PROB_TOL / 10])


@pytest.mark.parametrize("bad", [[0.5, 0.6], [1.2, -0.2], [], [[0.5, 0.5]], [np.nan, 1.0]])
def test_probability_vector_rejects_invalid(bad):
    assert not linalg.is_probability_vector(bad)


def test_validate_probability_vector_explains_the_problem():
    with pytest.raises(ValueError, match="add up to 1"):
        linalg.validate_probability_vector([0.5, 0.6], name="pi0")
    with pytest.raises(ValueError, match="negative"):
        linalg.validate_probability_vector([1.2, -0.2])


def test_stochastic_matrix_accepts_valid():
    assert linalg.is_stochastic_matrix(P_EXAMPLE)
    assert linalg.is_stochastic_matrix(np.eye(3))


@pytest.mark.parametrize("bad", [
    np.array([[0.5, 0.5], [0.4, 0.4]]),  # row 2 sums to 0.8
    np.array([[1.1, -0.1], [0.5, 0.5]]),  # negative entry
    np.array([[0.5, 0.5, 0.0], [0.5, 0.5, 0.0]]),  # not square
])
def test_stochastic_matrix_rejects_invalid(bad):
    assert not linalg.is_stochastic_matrix(bad)
    with pytest.raises(ValueError):
        linalg.validate_stochastic_matrix(bad)


def test_row_normalize_makes_a_stochastic_matrix_without_changing_input():
    counts = np.array([[90.0, 5.0, 5.0], [30.0, 50.0, 20.0], [4.0, 1.0, 95.0]])
    original = counts.copy()
    P = linalg.row_normalize(counts)
    assert linalg.is_stochastic_matrix(P)
    np.testing.assert_allclose(P[0], [0.90, 0.05, 0.05])
    np.testing.assert_array_equal(counts, original)


def test_row_normalize_rejects_empty_row():
    with pytest.raises(ValueError, match="row 1"):
        linalg.row_normalize(np.array([[1.0, 1.0], [0.0, 0.0]]))


# ---------- Topic 16: matrix multiplication by hand ----------

def test_manual_matmul_equals_numpy_on_random_matrices():
    rng = np.random.default_rng(SEED)
    for rows, inner, cols in [(3, 3, 3), (2, 4, 5), (1, 3, 3)]:
        a = rng.random((rows, inner))
        b = rng.random((inner, cols))
        np.testing.assert_allclose(linalg.matmul_manual(a, b), a @ b)


def test_manual_matmul_rejects_wrong_shapes():
    with pytest.raises(ValueError, match="shape"):
        linalg.matmul_manual(np.ones((2, 3)), np.ones((2, 3)))


def test_manual_vector_times_matrix_equals_numpy():
    pi0 = np.array([0.6, 0.03, 0.37])
    np.testing.assert_allclose(linalg.vecmat_manual(pi0, P_EXAMPLE), pi0 @ P_EXAMPLE)


def test_product_of_stochastic_matrices_is_stochastic():
    assert linalg.is_stochastic_matrix(linalg.matmul_manual(P_EXAMPLE, P_EXAMPLE))


# ---------- Topics 14-15: square matrices, identity, powers ----------

def test_is_square():
    assert linalg.is_square(P_EXAMPLE)
    assert not linalg.is_square(np.ones((2, 3)))
    assert not linalg.is_square(np.ones(3))


def test_power_zero_is_identity_and_power_one_is_p():
    np.testing.assert_allclose(linalg.matrix_power(P_EXAMPLE, 0), np.eye(3))
    np.testing.assert_allclose(linalg.matrix_power(P_EXAMPLE, 1), P_EXAMPLE)


@pytest.mark.parametrize("t", [2, 5, 12, 60])
def test_manual_power_equals_numpy_power(t):
    np.testing.assert_allclose(
        linalg.matrix_power_manual(P_EXAMPLE, t), np.linalg.matrix_power(P_EXAMPLE, t)
    )


def test_matrix_power_rejects_negative_exponent():
    with pytest.raises(ValueError, match="t >= 0"):
        linalg.matrix_power(P_EXAMPLE, -1)


def test_eigenvalues_of_stochastic_matrix_start_with_one_and_are_inside_unit_circle():
    values = linalg.eigenvalues_sorted(P_EXAMPLE)
    assert np.isclose(values[0], 1.0)
    assert np.all(np.abs(values) <= 1.0 + PROB_TOL)
    assert np.all(np.diff(np.abs(values)) <= PROB_TOL)  # sorted by size, largest first


def test_left_eigenvector_for_one_is_fixed_by_p():
    v = linalg.left_eigenvector(P_EXAMPLE, eigenvalue=1.0)
    np.testing.assert_allclose(v @ P_EXAMPLE, v, atol=1e-12)
