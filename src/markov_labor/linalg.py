"""Linear algebra tools for Markov chains (Topics 14-17).

- Topic 14: a distribution is a row vector, the dynamics is a matrix.
- Topic 15: P is a square n x n matrix; identity, powers P^t, eigenvalues.
- Topic 16: matrix multiplication written by hand with loops, checked against numpy's @.
- Topic 17: validators for probability vectors and row-stochastic matrices, with a tolerance.

All functions return new arrays and never change their inputs.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from markov_labor import PROB_TOL

ArrayLike = Sequence[float] | np.ndarray


# ---------------------------------------------------------------------------
# Topic 17: probability vectors and stochastic matrices
# ---------------------------------------------------------------------------

def _probability_vector_problem(values: ArrayLike, tol: float) -> str | None:
    """Return a short reason why `values` is not a probability vector, or None if it is."""
    v = np.asarray(values, dtype=float)
    if v.ndim != 1 or v.size == 0:
        return "must be a non-empty 1-D vector"
    if not np.all(np.isfinite(v)):
        return "has values that are not finite numbers"
    if np.any(v < -tol):
        return "has negative entries"
    if abs(v.sum() - 1.0) > tol:
        return f"must add up to 1 (sum = {v.sum():.12f})"
    return None


def is_probability_vector(values: ArrayLike, tol: float = PROB_TOL) -> bool:
    """True if all entries are >= 0 and they add up to 1 (within `tol`)."""
    return _probability_vector_problem(values, tol) is None


def validate_probability_vector(
    values: ArrayLike, name: str = "vector", tol: float = PROB_TOL
) -> np.ndarray:
    """Return `values` as a float array, or raise ValueError explaining what is wrong."""
    problem = _probability_vector_problem(values, tol)
    if problem:
        raise ValueError(f"{name} is not a probability vector: it {problem}.")
    return np.asarray(values, dtype=float).copy()


def is_square(matrix: np.ndarray) -> bool:
    """True if the array is 2-D with the same number of rows and columns."""
    m = np.asarray(matrix)
    return m.ndim == 2 and m.shape[0] == m.shape[1]


def _stochastic_matrix_problem(matrix: np.ndarray, tol: float) -> str | None:
    m = np.asarray(matrix, dtype=float)
    if not is_square(m):
        return f"must be square (shape = {m.shape})"
    for i, row in enumerate(m):
        problem = _probability_vector_problem(row, tol)
        if problem:
            return f"row {i} {problem}"
    return None


def is_stochastic_matrix(matrix: np.ndarray, tol: float = PROB_TOL) -> bool:
    """True if the matrix is square and every row is a probability vector."""
    return _stochastic_matrix_problem(matrix, tol) is None


def validate_stochastic_matrix(
    matrix: np.ndarray, name: str = "P", tol: float = PROB_TOL
) -> np.ndarray:
    """Return the matrix as a float array, or raise ValueError explaining what is wrong."""
    problem = _stochastic_matrix_problem(matrix, tol)
    if problem:
        raise ValueError(f"{name} is not a stochastic matrix: {problem}.")
    return np.asarray(matrix, dtype=float).copy()


def row_normalize(counts: np.ndarray) -> np.ndarray:
    """Divide each row by its total so each row adds up to 1.

    Used to turn flow counts into transition probabilities. A row with total 0
    has no information, so it raises ValueError.
    """
    c = np.asarray(counts, dtype=float)
    if np.any(c < 0):
        raise ValueError("Counts cannot be negative.")
    totals = c.sum(axis=1)
    empty = np.flatnonzero(totals <= 0)
    if empty.size:
        raise ValueError(f"Cannot normalize: row {empty[0]} has no counts.")
    return c / totals[:, None]


# ---------------------------------------------------------------------------
# Topic 16: matrix multiplication by hand
# ---------------------------------------------------------------------------

def matmul_manual(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Multiply two matrices with three loops: C[i, j] = sum_k A[i, k] * B[k, j].

    Slow, but it shows exactly what matrix multiplication does.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"Cannot multiply: shape {a.shape} times shape {b.shape}.")
    rows, inner = a.shape
    cols = b.shape[1]
    result = np.zeros((rows, cols))
    for i in range(rows):
        for j in range(cols):
            total = 0.0
            for k in range(inner):
                total += a[i, k] * b[k, j]
            result[i, j] = total
    return result


def vecmat_manual(vector: ArrayLike, matrix: np.ndarray) -> np.ndarray:
    """Row vector times matrix by hand: (v P)[j] = sum_i v[i] * P[i, j]."""
    row = np.asarray(vector, dtype=float).reshape(1, -1)
    return matmul_manual(row, matrix)[0]


# ---------------------------------------------------------------------------
# Topic 15: identity, powers and eigenvalues of square matrices
# ---------------------------------------------------------------------------

def _check_power_args(matrix: np.ndarray, t: int) -> np.ndarray:
    m = np.asarray(matrix, dtype=float)
    if not is_square(m):
        raise ValueError(f"Only square matrices have powers (shape = {m.shape}).")
    if t < 0:
        raise ValueError(f"Power must be t >= 0 (got {t}).")
    return m


def matrix_power_manual(matrix: np.ndarray, t: int) -> np.ndarray:
    """P^t by repeated manual multiplication. P^0 is the identity matrix."""
    m = _check_power_args(matrix, t)
    result = np.eye(m.shape[0])
    for _ in range(t):
        result = matmul_manual(result, m)
    return result


def matrix_power(matrix: np.ndarray, t: int) -> np.ndarray:
    """P^t with numpy (fast). P^0 is the identity matrix."""
    m = _check_power_args(matrix, t)
    return np.linalg.matrix_power(m, t)


def eigenvalues_sorted(matrix: np.ndarray) -> np.ndarray:
    """Eigenvalues sorted by absolute size, largest first.

    For a stochastic matrix the first one is 1. The second one (lambda_2) controls how
    fast the chain forgets its starting point.
    """
    values = np.linalg.eigvals(np.asarray(matrix, dtype=float))
    values = np.real_if_close(values)
    return values[np.argsort(-np.abs(values), kind="stable")]


def left_eigenvector(matrix: np.ndarray, eigenvalue: float = 1.0) -> np.ndarray:
    """Left eigenvector v with v P = eigenvalue * v (scaled so its entries add up to 1).

    A left eigenvector of P is a normal (right) eigenvector of P transposed.
    """
    m = np.asarray(matrix, dtype=float)
    values, vectors = np.linalg.eig(m.T)
    index = int(np.argmin(np.abs(values - eigenvalue)))
    v = np.real(vectors[:, index])
    return v / v.sum()
