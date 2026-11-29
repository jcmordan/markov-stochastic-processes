"""Random variables built on the labor market chain (Topics 1-10).

Topic 1: X_t = labor state of a random adult in month t, a random variable with values in {E, U, N}.
The state is a label, so to compute E[.] and Var(.) we use NUMERIC random variables built from it:
  - Y = g(X): monthly income by state (illustrative values, see INCOME_BY_STATE);
  - 1{X = U}: indicator of being unemployed (a Bernoulli random variable);
  - T: months until an unemployed person leaves unemployment (Geometric).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from markov_labor import STATE_NAMES, STATES
from markov_labor import linalg

# Illustrative values (round numbers, approved by the team). USD per month.
INCOME_BY_STATE: dict[str, float] = {"E": 5000.0, "U": 2000.0, "N": 0.0}
BENEFIT_PER_MONTH: float = INCOME_BY_STATE["U"]
DEFAULT_BENEFIT_CAP_MONTHS: int = 6  # most US states pay about 26 weeks
WEEKS_PER_MONTH: float = 52.0 / 12.0


# ---------------------------------------------------------------------------
# Topics 2-4: PMF, expectation, variance
# ---------------------------------------------------------------------------

def pmf_table(probabilities: np.ndarray) -> pd.DataFrame:
    """Topic 2: the PMF of X as a table (state, name, probability)."""
    p = linalg.validate_probability_vector(probabilities, name="PMF")
    return pd.DataFrame({
        "state": list(STATES),
        "name": [STATE_NAMES[s] for s in STATES],
        "probability": p,
    })


def income_values() -> np.ndarray:
    """Values of Y = g(X) = monthly income, in the order of STATES."""
    return np.array([INCOME_BY_STATE[s] for s in STATES])


def indicator_values(state: str) -> np.ndarray:
    """Values of the indicator 1{X = state}: 1 for that state, 0 for the others."""
    return np.array([1.0 if s == state else 0.0 for s in STATES])


def expectation(values: np.ndarray, probabilities: np.ndarray) -> float:
    """Topic 3: E[V] = sum of value * probability."""
    p = linalg.validate_probability_vector(probabilities)
    return float(np.dot(np.asarray(values, dtype=float), p))


def variance(values: np.ndarray, probabilities: np.ndarray) -> float:
    """Topic 4: Var(V) = E[(V - E[V])^2]."""
    v = np.asarray(values, dtype=float)
    mean = expectation(v, probabilities)
    return float(np.dot((v - mean) ** 2, np.asarray(probabilities, dtype=float)))


def standard_deviation(values: np.ndarray, probabilities: np.ndarray) -> float:
    """Topic 4: sigma = square root of the variance (same units as the values)."""
    return float(np.sqrt(variance(values, probabilities)))


# ---------------------------------------------------------------------------
# Topic 3a: expectation and games of chance (insurance as a bet)
# ---------------------------------------------------------------------------

def expected_gain(probability: float, payout: float, premium: float) -> float:
    """Expected gain of the worker per month: probability * payout - premium."""
    return probability * payout - premium


def fair_premium(probability: float, payout: float) -> float:
    """Premium that makes the bet fair (expected gain = 0): probability * payout."""
    return probability * payout


# ---------------------------------------------------------------------------
# Topics 5-6: joint distribution and independence
# ---------------------------------------------------------------------------

def joint_from_counts(counts: np.ndarray) -> np.ndarray:
    """Topic 5: P(X_t = i, X_t+1 = j) = count(i -> j) / all counts."""
    c = np.asarray(counts, dtype=float)
    if np.any(c < 0) or c.sum() <= 0:
        raise ValueError("Counts must be non-negative with a positive total.")
    return c / c.sum()


def joint_from_markov(pi: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Topic 5: P(X_t = i, X_t+1 = j) = pi_i * P_ij."""
    p = linalg.validate_probability_vector(pi, name="pi")
    return p[:, None] * linalg.validate_stochastic_matrix(P)


def marginals(joint: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row marginal (this month) and column marginal (next month) of a joint table."""
    j = np.asarray(joint, dtype=float)
    return j.sum(axis=1), j.sum(axis=0)


def max_independence_gap(joint: np.ndarray) -> float:
    """Largest relative gap between the joint and the product of marginals.

    Independent means joint = row marginal x column marginal in EVERY cell, so the gap is 0.
    """
    row, col = marginals(joint)
    product = np.outer(row, col)
    safe = np.where(product > 0, product, 1.0)
    return float(np.max(np.abs(np.asarray(joint) - product) / safe))


def sample_joint_counts(joint: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw n (this month, next month) pairs from a joint table; return the count table."""
    j = np.asarray(joint, dtype=float)
    flat = rng.multinomial(n, j.ravel() / j.sum())
    return flat.reshape(j.shape)


@dataclass(frozen=True)
class ChiSquareResult:
    statistic: float
    p_value: float
    dof: int
    cramers_v: float  # effect size between 0 (independent) and 1 (fully dependent)


def chi_square_independence(counts: np.ndarray) -> ChiSquareResult:
    """Topic 6: chi-square test of independence on a table of counts (real people, not thousands)."""
    c = np.asarray(counts, dtype=float)
    statistic, p_value, dof, _ = stats.chi2_contingency(c, correction=False)
    smaller_side = min(c.shape) - 1
    cramers_v = float(np.sqrt(statistic / (c.sum() * smaller_side)))
    return ChiSquareResult(float(statistic), float(p_value), int(dof), cramers_v)


@dataclass(frozen=True)
class ZeroCovarianceExample:
    x_values: np.ndarray
    y_values: np.ndarray
    joint: np.ndarray
    covariance: float


def zero_covariance_example() -> ZeroCovarianceExample:
    """Topic 6: Cov = 0 but NOT independent.

    D = change in a person's work hours, equally likely -1, 0 or +1 (hundreds of hours).
    S = D^2 = "size of the change". S is fully decided by D, so they are dependent,
    but the positive and negative sides cancel and Cov(D, S) = 0.
    """
    x_values = np.array([-1.0, 0.0, 1.0])
    y_values = np.array([0.0, 1.0])
    joint = np.zeros((3, 2))
    for i, x in enumerate(x_values):
        joint[i, int(x ** 2)] = 1.0 / 3.0
    px, py = marginals(joint)
    e_xy = float(np.sum(joint * np.outer(x_values, y_values)))
    cov = e_xy - float(px @ x_values) * float(py @ y_values)
    return ZeroCovarianceExample(x_values, y_values, joint, cov)


# ---------------------------------------------------------------------------
# Topics 7-9: function of a RV, Geometric (discrete), Exponential (continuous)
# ---------------------------------------------------------------------------

def _check_probability(p: float) -> float:
    if not 0.0 < p <= 1.0:
        raise ValueError(f"Probability must be in (0, 1] (got {p}).")
    return float(p)


def exit_probability(P: np.ndarray) -> float:
    """Monthly chance of leaving unemployment: P(U -> E) + P(U -> N)."""
    u = STATES.index("U")
    return float(1.0 - linalg.validate_stochastic_matrix(P)[u, u])


def geometric_pmf(k: np.ndarray, p: float) -> np.ndarray:
    """Topic 8: P(T = k) = (1 - p)^(k - 1) * p, for k = 1, 2, 3, ... months."""
    return stats.geom.pmf(k, _check_probability(p))


def geometric_cdf(k: np.ndarray, p: float) -> np.ndarray:
    """Topic 10: P(T <= k) = 1 - (1 - p)^k (0 for k < 1)."""
    return stats.geom.cdf(k, _check_probability(p))


def geometric_mean(p: float) -> float:
    """E[T] = 1 / p months."""
    return 1.0 / _check_probability(p)


def geometric_variance(p: float) -> float:
    """Var(T) = (1 - p) / p^2."""
    p = _check_probability(p)
    return (1.0 - p) / p ** 2


def exponential_rate(p: float) -> float:
    """Topic 9: rate lambda so that P(T_cont > k) = (1 - p)^k at whole months.

    lambda = -ln(1 - p). Then the Geometric is the Exponential rounded up to whole months.
    """
    p = _check_probability(p)
    if p == 1.0:
        raise ValueError("p = 1 means everybody leaves at once; no Exponential exists.")
    return float(-np.log1p(-p))


def exponential_pdf(x: np.ndarray, rate: float) -> np.ndarray:
    """f(x) = lambda * exp(-lambda x) for x >= 0."""
    return stats.expon.pdf(x, scale=1.0 / rate)


def exponential_cdf(x: np.ndarray, rate: float) -> np.ndarray:
    """F(x) = 1 - exp(-lambda x) for x >= 0."""
    return stats.expon.cdf(x, scale=1.0 / rate)


def exponential_mean(rate: float) -> float:
    """E[T_cont] = 1 / lambda (a bit less than the Geometric mean, which counts whole months)."""
    return 1.0 / rate


def capped_benefit(
    months: float | np.ndarray, cap: int, benefit: float = BENEFIT_PER_MONTH
) -> float | np.ndarray:
    """Topic 7: g(T) = benefit * min(T, cap). A nonlinear (concave) function of T."""
    return benefit * np.minimum(months, cap)


def expected_capped_benefit(p: float, cap: int, benefit: float = BENEFIT_PER_MONTH) -> float:
    """E[g(T)] = benefit * E[min(T, cap)] = benefit * (1 - (1 - p)^cap) / p, for T ~ Geometric(p)."""
    p = _check_probability(p)
    if cap < 0:
        raise ValueError("Cap must be >= 0 months.")
    return float(benefit * (1.0 - (1.0 - p) ** cap) / p)


def months_to_weeks(months: float) -> float:
    """Convert months to weeks (1 month = 52/12 weeks)."""
    return months * WEEKS_PER_MONTH


# ---------------------------------------------------------------------------
# Topic 10: CDFs
# ---------------------------------------------------------------------------

def step_cdf(x: np.ndarray, values: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    """F(x) = P(V <= x) for a discrete V. It is a step function from 0 to 1."""
    v = np.asarray(values, dtype=float)
    p = linalg.validate_probability_vector(probabilities)
    order = np.argsort(v)
    cumulative = np.cumsum(p[order])
    positions = np.searchsorted(v[order], np.asarray(x, dtype=float), side="right")
    return np.concatenate([[0.0], cumulative])[positions]


def empirical_cdf(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Empirical CDF: sorted distinct values and the share of samples <= each value."""
    s = np.sort(np.asarray(samples, dtype=float))
    values, counts = np.unique(s, return_counts=True)
    return values, np.cumsum(counts) / s.size
