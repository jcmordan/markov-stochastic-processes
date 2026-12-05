"""The methods of the EST-8515 class notes, applied to the labor market.

The project uses the same tools taught in class, step by step:
  - descriptive statistics: sample variance with n - 1, coefficient of variation;
  - Bayes' theorem (prior x likelihood, normalized);
  - Binomial, Poisson and the Normal approximation to the Binomial (continuity correction);
  - hypothesis tests in four steps: (1) H0 and Ha, (2) test statistic, (3) decision rule with the
    critical value for alpha, (4) conclusion, plus the p-value;
  - the chi-square distribution: critical values, the independence test, and the confidence
    interval for a variance: (n - 1) s^2 / chi2_R < sigma^2 < (n - 1) s^2 / chi2_L.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import stats

from markov_labor import random_vars as rv

Tail = Literal["two", "left", "right"]
TAILS: tuple[str, ...] = ("two", "left", "right")
DEFAULT_ALPHA: float = 0.05
CONTINUITY: float = 0.5  # continuity correction of the Normal approximation


# ---------------------------------------------------------------------------
# Input checks
# ---------------------------------------------------------------------------

def _check_alpha(alpha: float) -> float:
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"Significance level alpha must be in (0, 1) (got {alpha}).")
    return float(alpha)


def _check_tail(tail: str) -> str:
    if tail not in TAILS:
        raise ValueError(f"Tail must be one of {TAILS} (got {tail!r}).")
    return tail


def _check_positive(value: float, name: str) -> float:
    if not value > 0:
        raise ValueError(f"{name} must be positive (got {value}).")
    return float(value)


def _check_size(n: int, minimum: int = 1) -> int:
    if int(n) != n or n < minimum:
        raise ValueError(f"Sample size must be an integer >= {minimum} (got {n}).")
    return int(n)


def _check_probability(p: float) -> float:
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"Probability must be in [0, 1] (got {p}).")
    return float(p)


# ---------------------------------------------------------------------------
# Descriptive statistics
# ---------------------------------------------------------------------------

def sample_variance(values: np.ndarray) -> float:
    """s^2 = sum (x - mean)^2 / (n - 1), the unbiased estimator of sigma^2."""
    x = np.asarray(values, dtype=float)
    _check_size(x.size, minimum=2)
    return float(x.var(ddof=1))


def coefficient_of_variation(mean: float, sd: float) -> float:
    """CV = (s / mean) x 100: spread relative to the mean, in percent."""
    if mean == 0:
        raise ValueError("The coefficient of variation needs a non-zero mean.")
    return float(sd / mean * 100.0)


# ---------------------------------------------------------------------------
# Bayes' theorem
# ---------------------------------------------------------------------------

def bayes_posterior(prior: np.ndarray, likelihood: np.ndarray, observed: int) -> np.ndarray:
    """P(cause i | observed) = P(i) P(observed | i) / sum_k P(k) P(observed | k).

    prior[i] = P(i); likelihood[i, j] = P(observation j | cause i) (each row is a distribution).
    On the chain: prior = pi (this month), likelihood = P, observed = next month's state, so the
    answer says where people in that state came from.
    """
    p = np.asarray(prior, dtype=float)
    joint = p * np.asarray(likelihood, dtype=float)[:, observed]
    total = joint.sum()
    if total <= 0:
        raise ValueError("The observation has probability 0 under every cause.")
    return joint / total


# ---------------------------------------------------------------------------
# Binomial, Poisson and the Normal approximation
# ---------------------------------------------------------------------------

def binomial_pmf(k: int, n: int, p: float) -> float:
    """P(X = k) = nCk p^k (1 - p)^(n - k)."""
    return float(stats.binom.pmf(k, _check_size(n), _check_probability(p)))


def binomial_mean(n: int, p: float) -> float:
    """E[X] = n p."""
    return _check_size(n) * _check_probability(p)


def binomial_variance(n: int, p: float) -> float:
    """Var(X) = n p q, with q = 1 - p."""
    p = _check_probability(p)
    return _check_size(n) * p * (1.0 - p)


def binomial_at_least(k: int, n: int, p: float) -> float:
    """P(X >= k) = 1 - P(X <= k - 1), from the cumulative Binomial."""
    return float(stats.binom.sf(k - 1, _check_size(n), _check_probability(p)))


def poisson_pmf(k: int, rate: float) -> float:
    """P(X = k) = lambda^k e^(-lambda) / k!."""
    return float(stats.poisson.pmf(k, _check_positive(rate, "Poisson rate")))


def poisson_at_least(k: int, rate: float) -> float:
    """P(X >= k) = 1 - P(X <= k - 1)."""
    return float(stats.poisson.sf(k - 1, _check_positive(rate, "Poisson rate")))


@dataclass(frozen=True)
class NormalApproximation:
    mean: float  # n p
    sd: float  # sqrt(n p q)
    z_low: float
    z_high: float
    probability: float


def normal_approx_binomial(k_low: int, k_high: int | None, n: int, p: float) -> NormalApproximation:
    """P(k_low <= X <= k_high) for X ~ Binomial(n, p), with the Normal curve and the continuity
    correction: Z from (k_low - 0.5 - np) / sqrt(npq) to (k_high + 0.5 - np) / sqrt(npq).
    k_high = None means 'or more'."""
    mean = binomial_mean(n, p)
    sd = float(np.sqrt(binomial_variance(n, p)))
    _check_positive(sd, "Binomial standard deviation")
    z_low = (k_low - CONTINUITY - mean) / sd
    z_high = np.inf if k_high is None else (k_high + CONTINUITY - mean) / sd
    probability = float(stats.norm.cdf(z_high) - stats.norm.cdf(z_low))
    return NormalApproximation(mean, sd, float(z_low), float(z_high), probability)


# ---------------------------------------------------------------------------
# Hypothesis tests (four steps)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TestResult:
    """Steps 2-4 of a test: the statistic, the critical value for alpha, the p-value and the decision."""

    statistic: float
    critical: float  # boundary of the rejection region (its absolute value for two tails)
    p_value: float
    reject: bool
    alpha: float
    tail: str

    __test__ = False  # not a pytest test class


def _z_decision(z: float, alpha: float, tail: str) -> TestResult:
    if tail == "two":
        critical = float(stats.norm.ppf(1.0 - alpha / 2.0))
        p_value = float(2.0 * stats.norm.sf(abs(z)))
        reject = abs(z) > critical
    elif tail == "right":
        critical = float(stats.norm.ppf(1.0 - alpha))
        p_value = float(stats.norm.sf(z))
        reject = z > critical
    else:
        critical = float(stats.norm.ppf(alpha))
        p_value = float(stats.norm.cdf(z))
        reject = z < critical
    return TestResult(float(z), critical, p_value, bool(reject), alpha, tail)


def z_test_mean(sample_mean: float, mu0: float, sigma: float, n: int,
                alpha: float = DEFAULT_ALPHA, tail: Tail = "two") -> TestResult:
    """H0: mu = mu0 (or <=, >=). Z = (mean - mu0) / (sigma / sqrt(n))."""
    _check_positive(sigma, "Standard deviation")
    z = (sample_mean - mu0) / (sigma / np.sqrt(_check_size(n)))
    return _z_decision(float(z), _check_alpha(alpha), _check_tail(tail))


def z_test_proportion(p_hat: float, p0: float, n: int,
                      alpha: float = DEFAULT_ALPHA, tail: Tail = "two") -> TestResult:
    """H0: p = p0. Z = (p_hat - p0) / sqrt(p0 (1 - p0) / n), the Binomial standard error."""
    if not 0.0 < p0 < 1.0:
        raise ValueError(f"p0 must be in (0, 1) (got {p0}).")
    z = (_check_probability(p_hat) - p0) / np.sqrt(p0 * (1.0 - p0) / _check_size(n))
    return _z_decision(float(z), _check_alpha(alpha), _check_tail(tail))


# ---------------------------------------------------------------------------
# Chi-square
# ---------------------------------------------------------------------------

def chi_square_critical(dof: int, area: float, side: Literal["left", "right"] = "right") -> float:
    """Critical value with `area` in the chosen tail (Table H of the notes)."""
    _check_size(dof)
    _check_alpha(area)
    q = 1.0 - area if side == "right" else area
    return float(stats.chi2.ppf(q, dof))


def chi_square_independence_test(counts: np.ndarray, alpha: float = DEFAULT_ALPHA) -> TestResult:
    """H0: this month and next month are independent. Reject if chi2 > critical (right tail)."""
    result = rv.chi_square_independence(counts)
    critical = chi_square_critical(result.dof, _check_alpha(alpha), side="right")
    return TestResult(result.statistic, critical, result.p_value, result.statistic > critical, alpha, "right")


@dataclass(frozen=True)
class VarianceInterval:
    """(n - 1) s^2 / chi2_R < sigma^2 < (n - 1) s^2 / chi2_L, and its square root for sigma."""

    var_low: float
    var_high: float
    sd_low: float
    sd_high: float
    chi_left: float
    chi_right: float
    dof: int
    confidence: float

    def contains_sd(self, sigma: float) -> bool:
        return self.sd_low <= sigma <= self.sd_high


def variance_confidence_interval(s: float, n: int, confidence: float = 0.95) -> VarianceInterval:
    """Confidence interval for sigma^2 and sigma from a Normal sample of size n with sample sd s."""
    if s < 0:
        raise ValueError(f"Sample standard deviation must be >= 0 (got {s}).")
    dof = _check_size(n, minimum=2) - 1
    tail = _check_alpha(1.0 - confidence) / 2.0
    chi_left = chi_square_critical(dof, tail, side="left")
    chi_right = chi_square_critical(dof, tail, side="right")
    var_low, var_high = dof * s ** 2 / chi_right, dof * s ** 2 / chi_left
    return VarianceInterval(var_low, var_high, float(np.sqrt(var_low)), float(np.sqrt(var_high)),
                            chi_left, chi_right, dof, confidence)
