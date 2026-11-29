"""Markov chain model of the US labor market (Topics 18-20).

- Topic 18: estimate the transition matrix P from flow counts (maximum likelihood).
- Topic 19: state distribution pi(t) = pi(0) P^t, and forecasts vs real data.
- Topic 20: regularity, stationary distribution (two ways), convergence speed.
Also: monthly P_t over time and a sensitivity analysis.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from markov_labor import STATES
from markov_labor import data as data_mod
from markov_labor import linalg

UNEMPLOYED: int = STATES.index("U")
EMPLOYED: int = STATES.index("E")
MAX_MIXING_STEPS: int = 10_000


@dataclass(frozen=True)
class PeriodModel:
    """A fitted Markov chain for one period."""

    period: data_mod.Period
    flows: data_mod.FlowSummary
    P: np.ndarray
    stationary: np.ndarray


# ---------------------------------------------------------------------------
# Topic 18: transition matrix
# ---------------------------------------------------------------------------

def estimate_transition_matrix(counts: np.ndarray) -> np.ndarray:
    """Maximum likelihood estimate of P: P[i, j] = count(i -> j) / count(i -> any)."""
    return linalg.validate_stochastic_matrix(linalg.row_normalize(counts))


def fit_period(df: pd.DataFrame, period: data_mod.Period) -> PeriodModel:
    """Estimate P and its stationary distribution from the summed flows of one period."""
    flows = data_mod.period_flow_counts(df, period)
    P = estimate_transition_matrix(flows.counts)
    return PeriodModel(period, flows, P, stationary_by_eigenvector(P))


def monthly_transition_matrices(df: pd.DataFrame) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """One estimated P_t per month (shape: months x 3 x 3), to see how the rules change."""
    months, flows = data_mod.monthly_flows(df)
    matrices = np.stack([estimate_transition_matrix(f) for f in flows])
    return months, matrices


# ---------------------------------------------------------------------------
# Topic 19: state distribution
# ---------------------------------------------------------------------------

def distribution_path(pi0: np.ndarray, P: np.ndarray, steps: int) -> np.ndarray:
    """Return pi(0), pi(1), ..., pi(steps) with pi(t+1) = pi(t) P. Shape: (steps + 1, n)."""
    pi = linalg.validate_probability_vector(pi0, name="pi(0)")
    P = linalg.validate_stochastic_matrix(P)
    path = [pi]
    for _ in range(steps):
        path.append(path[-1] @ P)
    return np.vstack(path)


def unemployment_rate(shares: np.ndarray) -> float:
    """Unemployment rate = U / (E + U), from a distribution over (E, U, N)."""
    s = np.asarray(shares, dtype=float)
    return float(s[UNEMPLOYED] / (s[EMPLOYED] + s[UNEMPLOYED]))


def forecast_vs_actual(
    df: pd.DataFrame, P: np.ndarray, start: str | pd.Timestamp, end: str | pd.Timestamp
) -> pd.DataFrame:
    """Start from the real distribution in `start`, apply P each month, compare with reality.

    Returns one row per month with the predicted and the actual unemployment rate
    (both as fractions). Months without real data have an empty actual value.
    """
    shares = data_mod.stock_distribution(df)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    months = pd.date_range(start, end, freq="MS")
    path = distribution_path(data_mod.stock_distribution_at(df, start), P, len(months) - 1)
    predicted = [unemployment_rate(row) for row in path]
    actual = shares.reindex(months).apply(
        lambda row: unemployment_rate(row.to_numpy()) if row.notna().all() else np.nan, axis=1
    )
    return pd.DataFrame({"predicted_rate": predicted, "actual_rate": actual.to_numpy()},
                        index=months)


# ---------------------------------------------------------------------------
# Topic 20: regularity, stationary distribution, convergence
# ---------------------------------------------------------------------------

def regularity(P: np.ndarray) -> tuple[bool, int | None]:
    """Is the chain regular? Returns (True, smallest k with all entries of P^k > 0).

    For n states it is enough to check k up to (n - 1)^2 + 1 (Wielandt's bound).
    """
    P = linalg.validate_stochastic_matrix(P)
    n = P.shape[0]
    power = np.eye(n)
    for k in range(1, (n - 1) ** 2 + 2):
        power = power @ P
        if np.all(power > 0):
            return True, k
    return False, None


def stationary_by_eigenvector(P: np.ndarray) -> np.ndarray:
    """Method 1: pi is the left eigenvector of P for eigenvalue 1, scaled to add up to 1."""
    pi = linalg.left_eigenvector(linalg.validate_stochastic_matrix(P), eigenvalue=1.0)
    pi = np.clip(pi, 0.0, None)  # remove tiny negative rounding noise like -1e-17
    return linalg.validate_probability_vector(pi / pi.sum())


def stationary_by_linear_system(P: np.ndarray) -> np.ndarray:
    """Method 2: solve pi (P - I) = 0 together with sum(pi) = 1.

    We replace one (redundant) equation of the system by the "sum = 1" equation.
    """
    P = linalg.validate_stochastic_matrix(P)
    n = P.shape[0]
    a = (P - np.eye(n)).T
    a[-1, :] = 1.0
    b = np.zeros(n)
    b[-1] = 1.0
    return linalg.validate_probability_vector(np.linalg.solve(a, b))


def second_eigenvalue_modulus(P: np.ndarray) -> float:
    """|lambda_2|: the distance to pi shrinks about like |lambda_2|^t."""
    return float(np.abs(linalg.eigenvalues_sorted(P)[1]))


def distance_to_stationary(pi0: np.ndarray, P: np.ndarray, steps: int) -> np.ndarray:
    """Total variation distance between pi(t) and pi, for t = 0..steps.

    TV distance = half of the sum of absolute differences (between 0 and 1).
    """
    pi = stationary_by_eigenvector(P)
    path = distribution_path(pi0, P, steps)
    return 0.5 * np.abs(path - pi).sum(axis=1)


def mixing_time(P: np.ndarray, threshold: float) -> int:
    """Smallest t such that from ANY single starting state the distance to pi is < threshold."""
    P = linalg.validate_stochastic_matrix(P)
    pi = stationary_by_eigenvector(P)
    power = np.eye(P.shape[0])
    for t in range(MAX_MIXING_STEPS + 1):
        if np.max(0.5 * np.abs(power - pi).sum(axis=1)) < threshold:
            return t
        power = power @ P
    raise ValueError(f"Chain did not mix within {MAX_MIXING_STEPS} steps.")


# ---------------------------------------------------------------------------
# Sensitivity analysis
# ---------------------------------------------------------------------------

def perturb_transition(P: np.ndarray, from_state: str, to_state: str, factor: float) -> np.ndarray:
    """Multiply P[i, j] by `factor` and take the difference from the diagonal P[i, i].

    Example: E -> U up by 10% means a few more employed people lose their job, and the
    same number fewer stay employed. Other rows do not change. Returns a new matrix.
    """
    i, j = STATES.index(from_state), STATES.index(to_state)
    if i == j:
        raise ValueError("Choose an off-diagonal cell; the diagonal absorbs the change.")
    new_P = linalg.validate_stochastic_matrix(P)  # returns a copy
    change = new_P[i, j] * (factor - 1.0)
    new_P[i, j] += change
    new_P[i, i] -= change
    if new_P[i, j] < 0 or new_P[i, i] < 0:
        raise ValueError("This change would make a probability negative.")
    return linalg.validate_stochastic_matrix(new_P)


def sensitivity_table(
    P: np.ndarray, from_state: str, to_state: str, factors: Iterable[float]
) -> pd.DataFrame:
    """Long-run distribution and unemployment rate for each change factor of one cell."""
    rows = []
    for factor in factors:
        new_P = perturb_transition(P, from_state, to_state, factor)
        pi = stationary_by_eigenvector(new_P)
        rows.append({
            "factor": factor,
            "probability": new_P[STATES.index(from_state), STATES.index(to_state)],
            **{f"pi_{s}": pi[k] for k, s in enumerate(STATES)},
            "unemployment_rate": unemployment_rate(pi),
        })
    return pd.DataFrame(rows)
