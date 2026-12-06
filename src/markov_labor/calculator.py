"""The probability calculator behind the live panel of the notebook.

One pure function, `calculate`, answers one of four questions about one distribution:
  - Binomial (n, p), Poisson (lambda), Normal approximation to the Binomial,
    Geometric (p, months) and Exponential (lambda, months);
  - P(X = k), P(X <= k), P(X >= k) and P(a <= X <= b).
It returns a frozen `CalculatorResult` with the probability, E, Var, the formula with the numbers
plugged in, the highlighted region and the data for the chart. It never prints and never draws.
Bad input raises ValueError with a plain-English message.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy import stats

from markov_labor import inference as inf
from markov_labor import random_vars as rv

MAX_TRIALS: int = 100_000  # largest n (keeps the chart fast)
MAX_RATE: float = 10_000.0  # largest Poisson lambda
MIN_EXPONENTIAL_RATE: float = 1e-9  # below this 1 / lambda^2 overflows (the mean is already 1e9 months)
CHART_SIGMAS: int = 4  # the chart shows mean +/- 4 standard deviations (and always the region)
MAX_CHART_POINTS: int = 2_000
CURVE_POINTS: int = 400
NORMAL_RULE_MIN: float = 5.0  # class rule: nq >= 5 and nq' >= 5

DISTRIBUTIONS: tuple[str, ...] = ("binomial", "poisson", "normal", "geometric", "exponential")
QUERIES: tuple[str, ...] = ("equal", "at_most", "at_least", "between")
DISCRETE, CONTINUOUS = "discrete", "continuous"

NORMAL_WARNING = "Class rule: the Normal approximation is reliable when nq >= 5 and nq' >= 5."
POINT_NOTE = "a continuous variable has probability 0 at a single point"
SIGMA_ZERO_MESSAGE = "The Normal approximation needs 0 < p < 1 (σ = 0 otherwise). Use the exact Binomial."


@dataclass(frozen=True)
class CalculatorResult:
    """Everything the panel shows for one question."""

    distribution: str
    query: str
    kind: str  # "discrete" (bars) or "continuous" (curve)
    title: str  # e.g. "Binomial(n = 1,000, p = 0.0141)"
    event: str  # e.g. "P(X ≥ 20)"
    probability: float
    mean: float
    variance: float
    formula: str
    region_low: float  # the asked region on the x-axis (may be -inf or +inf)
    region_high: float
    chart_x: tuple[float, ...]
    chart_y: tuple[float, ...]
    exact_binomial: float | None = None  # Normal approximation only: the exact answer
    warning: str | None = None
    note: str | None = None

    @property
    def sd(self) -> float:
        """Standard deviation, the square root of the variance."""
        return math.sqrt(self.variance)


@dataclass(frozen=True)
class _Args:
    """The raw inputs of one question, before any check (unused ones keep their defaults)."""

    n: float
    p: float
    rate: float
    k: float
    a: float
    b: float


@dataclass(frozen=True)
class _Model:
    """A distribution with its parameters fixed (an exact one, not the Normal approximation).

    `rule` writes the "how it is computed" part of the formula text, e.g. the Binomial
    `C(n, k) × p^k × q^(n − k)`: a function (query, args) -> text, so each distribution owns its wording.
    """

    name: str
    variable: str  # "X" or "T"
    kind: str
    title: str
    frozen: Any  # a scipy frozen distribution
    mean: float
    variance: float
    support_min: float
    support_max: float
    rule: Callable[[str, _Args], str]


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------

def format_probability(probability: float) -> str:
    """'0.1234 (12.34 %)'. Four significant digits, so tiny values print as 3.2e-09, never 0.0000."""
    return f"{probability:.4g} ({probability * 100:.4g} %)"


def _num(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:.4g}"


def _event(query: str, variable: str, args: _Args) -> str:
    k, a, b = _num(args.k), _num(args.a), _num(args.b)
    return {"equal": f"P({variable} = {k})", "at_most": f"P({variable} ≤ {k})",
            "at_least": f"P({variable} ≥ {k})", "between": f"P({a} ≤ {variable} ≤ {b})"}[query]


def _cumulative_rule(query: str, args: _Args, at_most: str) -> str:
    """Rules shared by every discrete distribution, written with F(x) = P(X <= x)."""
    if query == "at_most":
        return at_most
    if query == "at_least":
        return f"1 − P(X ≤ {_num(args.k - 1)})"
    return f"P(X ≤ {_num(args.b)}) − P(X ≤ {_num(args.a - 1)})"


def _binomial_rule(query: str, args: _Args) -> str:
    n, p, k = int(args.n), args.p, args.k
    q = f"{1 - p:.4g}"
    if query == "equal":
        if k > n:
            return f"0 (k = {_num(k)} is larger than n = {n:,})"
        return f"C({n:,}, {_num(k)}) × {p:.4g}^{_num(k)} × {q}^{n - int(k):,}"
    sum_rule = f"sum of C({n:,}, i) × {p:.4g}^i × {q}^({n:,} − i) for i = 0 to {_num(k)}"
    return _cumulative_rule(query, args, sum_rule)


def _poisson_rule(query: str, args: _Args) -> str:
    lam = f"{args.rate:.4g}"
    if query == "equal":
        return f"e^(−{lam}) × {lam}^{_num(args.k)} / {_num(args.k)}!"
    sum_rule = f"sum of e^(−{lam}) × {lam}^i / i! for i = 0 to {_num(args.k)}"
    return _cumulative_rule(query, args, sum_rule)


def _geometric_rule(query: str, args: _Args) -> str:
    p, q = f"{args.p:.4g}", f"{1 - args.p:.4g}"
    k, a, b = _num(args.k), _num(args.a), _num(args.b)
    return {"equal": f"({q})^({k} − 1) × {p}", "at_most": f"1 − ({q})^{k}",
            "at_least": f"({q})^({k} − 1)",
            "between": f"({q})^({a} − 1) − ({q})^{b}"}[query]


def _exponential_rule(query: str, args: _Args) -> str:
    lam = f"{args.rate:.4g}"
    k, a, b = _num(args.k), _num(args.a), _num(args.b)
    return {"equal": "0", "at_most": f"1 − e^(−{lam} × {k})", "at_least": f"e^(−{lam} × {k})",
            "between": f"e^(−{lam} × {a}) − e^(−{lam} × {b})"}[query]


# ---------------------------------------------------------------------------
# Input checks (the only place that raises)
# ---------------------------------------------------------------------------

def _finite(value: float, name: str) -> float:
    """Reject booleans (True is not 1 trial) and NaN / infinity before any other check."""
    if isinstance(value, (bool, np.bool_)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number (got {value}).")
    return value


def _check_n(n: float) -> int:
    _finite(n, "n")
    if not (float(n).is_integer() and n >= 1):
        raise ValueError(f"n must be a whole number of at least 1 (got {n}).")
    if n > MAX_TRIALS:
        raise ValueError(f"n must be at most {MAX_TRIALS:,} (got {n}).")
    return int(n)


def _check_probability(p: float, open_low: bool) -> float:
    _finite(p, "p")
    if open_low and not 0 < p <= 1:
        raise ValueError(f"p must be greater than 0 and at most 1 (got {p}).")
    if not open_low and not 0 <= p <= 1:
        raise ValueError(f"p must be between 0 and 1 (got {p}).")
    return float(p)


def _check_rate(rate: float, limit: float | None, smallest: float = 0.0) -> float:
    _finite(rate, "λ")
    if not rate > 0:
        raise ValueError(f"λ must be greater than 0 (got {rate}).")
    if rate < smallest:
        raise ValueError(f"λ must be at least {smallest:g} (got {rate:g}).")
    if limit is not None and rate > limit:
        raise ValueError(f"λ must be at most {limit:,.0f} (got {rate}).")
    return float(rate)


def _check_point(value: float, name: str, kind: str, minimum: int) -> None:
    _finite(value, name)
    if kind == CONTINUOUS:
        if not value >= 0:
            raise ValueError(f"{name} must be 0 or more (got {value}).")
    elif not (float(value).is_integer() and value >= minimum):
        raise ValueError(f"{name} must be a whole number of at least {minimum} (got {value}).")


def _check_query(query: str, args: _Args, kind: str, minimum: int) -> None:
    """Check k (or a and b) for the chosen question."""
    if query == "between":
        _check_point(args.a, "a", kind, minimum)
        _check_point(args.b, "b", kind, minimum)
        if args.a > args.b:
            raise ValueError(f"a must be less than or equal to b (got a = {_num(args.a)}, b = {_num(args.b)}).")
    else:
        _check_point(args.k, "x" if kind == CONTINUOUS else "k", kind, minimum)


def _query_points(query: str, args: _Args) -> tuple[float, ...]:
    return (args.a, args.b) if query == "between" else (args.k,)


# ---------------------------------------------------------------------------
# Probabilities
# ---------------------------------------------------------------------------

def _bounds(query: str, args: _Args, support_min: float) -> tuple[float, float]:
    """The asked region [low, high] (inclusive; for a continuous variable the ends do not matter)."""
    return {"equal": (args.k, args.k), "at_most": (support_min, args.k),
            "at_least": (args.k, math.inf), "between": (args.a, args.b)}[query]


def _between(frozen: Any, low: float, high: float, step: int) -> float:
    """P(low <= V <= high); `step` is 1 for whole numbers, 0 for a continuous variable.

    Subtracts the two upper tails when the region lies above the mean, so a tiny answer keeps its digits.
    """
    below = low - step
    if below >= frozen.mean():
        return max(0.0, float(frozen.sf(below) - frozen.sf(high)))
    return max(0.0, float(frozen.cdf(high) - frozen.cdf(below)))


def _exact_probability(frozen: Any, query: str, low: float, high: float, step: int) -> float:
    if query == "equal":
        return float(frozen.pmf(low)) if step else 0.0
    if query == "at_most":
        return float(frozen.cdf(high))
    if query == "at_least":
        return float(frozen.sf(low - step))
    return _between(frozen, low, high, step)


def _normal_probability(query: str, args: _Args, mean: float, sd: float) -> float:
    """Normal curve with the continuity correction (k - 0.5, k + 0.5).

    Same Z values as inference.normal_approx_binomial, but a region above the mean subtracts the two
    upper tails (`sf`), so a far tail keeps its digits instead of becoming 0.
    """
    low, high = _bounds(query, args, -math.inf)
    z_low = (low - inf.CONTINUITY - mean) / sd if query != "at_most" else -math.inf
    z_high = (high + inf.CONTINUITY - mean) / sd if query != "at_least" else math.inf
    if z_low >= 0:
        return max(0.0, float(stats.norm.sf(z_low) - stats.norm.sf(z_high)))
    return max(0.0, float(stats.norm.cdf(z_high) - stats.norm.cdf(z_low)))


# ---------------------------------------------------------------------------
# Chart data
# ---------------------------------------------------------------------------

def _discrete_chart(model: _Model, points: tuple[float, ...]) -> tuple[tuple[float, ...], tuple[float, ...]]:
    sd = math.sqrt(model.variance)
    low = max(model.support_min, math.floor(min(*points, model.mean - CHART_SIGMAS * sd)))
    high = min(model.support_max, math.ceil(max(*points, model.mean + CHART_SIGMAS * sd)))
    high = max(high, low)
    step = max(1, math.ceil((high - low + 1) / MAX_CHART_POINTS))
    asked = [point for point in points if low <= point <= high]  # thinning must never skip the region
    x = np.union1d(np.arange(low, high + 1, step), asked)
    return tuple(float(v) for v in x), tuple(float(v) for v in model.frozen.pmf(x))


def _curve_chart(pdf: Callable[[np.ndarray], np.ndarray], mean: float, sd: float,
                 points: tuple[float, ...], floor_at_zero: bool) -> tuple[tuple[float, ...], tuple[float, ...]]:
    low = min(*points, mean - CHART_SIGMAS * sd)
    high = max(*points, mean + CHART_SIGMAS * sd)
    x = np.linspace(max(0.0, low) if floor_at_zero else low, high, CURVE_POINTS)
    return tuple(float(v) for v in x), tuple(float(v) for v in pdf(x))


# ---------------------------------------------------------------------------
# One distribution at a time
# ---------------------------------------------------------------------------

def _solve_exact(model: _Model, query: str, args: _Args, minimum: int) -> CalculatorResult:
    _check_query(query, args, model.kind, minimum)
    step = 1 if model.kind == DISCRETE else 0
    low, high = _bounds(query, args, model.support_min)
    probability = _exact_probability(model.frozen, query, low, high, step)
    event = _event(query, model.variable, args)
    points = _query_points(query, args)
    if model.kind == DISCRETE:
        chart_x, chart_y = _discrete_chart(model, points)
    else:
        chart_x, chart_y = _curve_chart(model.frozen.pdf, model.mean, math.sqrt(model.variance), points, True)
    note = POINT_NOTE if (model.kind == CONTINUOUS and query == "equal") else None
    formula = f"{event} = {model.rule(query, args)} = {probability:.4g}"
    return CalculatorResult(model.name, query, model.kind, model.title, event, probability, model.mean,
                            model.variance, formula, low, high, chart_x, chart_y, note=note)


def _binomial(query: str, args: _Args) -> CalculatorResult:
    n, p = _check_n(args.n), _check_probability(args.p, open_low=False)
    model = _Model("binomial", "X", DISCRETE, f"Binomial(n = {n:,}, p = {p:.4g})", stats.binom(n, p),
                   inf.binomial_mean(n, p), inf.binomial_variance(n, p), 0, n, _binomial_rule)
    return _solve_exact(model, query, args, minimum=0)


def _poisson(query: str, args: _Args) -> CalculatorResult:
    rate = _check_rate(args.rate, MAX_RATE)
    model = _Model("poisson", "X", DISCRETE, f"Poisson(λ = {rate:.4g})", stats.poisson(rate),
                   rate, rate, 0, math.inf, _poisson_rule)
    return _solve_exact(model, query, args, minimum=0)


def _geometric(query: str, args: _Args) -> CalculatorResult:
    p = _check_probability(args.p, open_low=True)
    model = _Model("geometric", "T", DISCRETE, f"Geometric(p = {p:.4g}), T in months", stats.geom(p),
                   rv.geometric_mean(p), rv.geometric_variance(p), 1, math.inf, _geometric_rule)
    return _solve_exact(model, query, args, minimum=1)


def exponential_variance(rate: float) -> float:
    """Var(T) = 1 / lambda^2."""
    return 1.0 / rate ** 2


def _exponential(query: str, args: _Args) -> CalculatorResult:
    rate = _check_rate(args.rate, None, MIN_EXPONENTIAL_RATE)
    model = _Model("exponential", "T", CONTINUOUS, f"Exponential(λ = {rate:.4g}), T in months",
                   stats.expon(scale=1.0 / rate), rv.exponential_mean(rate), exponential_variance(rate),
                   0, math.inf, _exponential_rule)
    return _solve_exact(model, query, args, minimum=0)


def _z_text(bound: float, mean: float, sd: float) -> str:
    return f"Z = ({_num(bound)} − {mean:.2f}) / {sd:.2f} = {(bound - mean) / sd:.2f}"


def _normal_formula(event: str, query: str, args: _Args, mean: float, sd: float, probability: float) -> str:
    low = {"equal": args.k, "at_least": args.k, "between": args.a}.get(query)
    high = {"equal": args.k, "at_most": args.k, "between": args.b}.get(query)
    low_c = None if low is None else low - inf.CONTINUITY
    high_c = None if high is None else high + inf.CONTINUITY
    parts = [f"{event} ≈ P({'−∞' if low_c is None else _num(low_c)} ≤ X ≤ "
             f"{'∞' if high_c is None else _num(high_c)}) with the continuity correction"]
    parts += [_z_text(c, mean, sd) for c in (low_c, high_c) if c is not None]
    return "; ".join(parts) + f"; probability = {probability:.4g}"


def _normal(query: str, args: _Args) -> CalculatorResult:
    n, p = _check_n(args.n), _check_probability(args.p, open_low=False)
    if not 0 < p < 1:
        raise ValueError(SIGMA_ZERO_MESSAGE)
    _check_query(query, args, DISCRETE, 0)
    mean, variance = inf.binomial_mean(n, p), inf.binomial_variance(n, p)
    sd = math.sqrt(variance)
    probability = _normal_probability(query, args, mean, sd)
    exact = _binomial(query, args).probability
    event = _event(query, "X", args)
    low, high = _bounds(query, args, -math.inf)
    shift = inf.CONTINUITY
    region = (low - shift if query != "at_most" else -math.inf,
              high + shift if query != "at_least" else math.inf)
    x, y = _curve_chart(lambda v: stats.norm.pdf(v, mean, sd), mean, sd, _query_points(query, args), False)
    warn = NORMAL_WARNING if min(mean, n - mean) < NORMAL_RULE_MIN else None
    return CalculatorResult("normal", query, CONTINUOUS, f"Normal approximation: μ = {mean:.4g}, σ = {sd:.4g} "
                            f"(Binomial n = {n:,}, p = {p:.4g})", event, probability, mean, variance,
                            _normal_formula(event, query, args, mean, sd, probability), region[0], region[1],
                            x, y, exact_binomial=exact, warning=warn)


_HANDLERS: dict[str, Callable[[str, _Args], CalculatorResult]] = {
    "binomial": _binomial, "poisson": _poisson, "normal": _normal,
    "geometric": _geometric, "exponential": _exponential,
}


def calculate(distribution: str, query: str, *, n: float = 1, p: float = 0.5, rate: float = 1.0,
              k: float = 0, a: float = 0, b: float = 0) -> CalculatorResult:
    """Answer one question. `distribution` is one of DISTRIBUTIONS, `query` one of QUERIES.

    n and p: Binomial and Normal approximation; p: Geometric; rate (lambda): Poisson and Exponential.
    k is used by equal / at_most / at_least; a and b by between. Raises ValueError on bad input.
    """
    if distribution not in _HANDLERS:
        raise ValueError(f"Distribution must be one of {DISTRIBUTIONS} (got {distribution!r}).")
    if query not in QUERIES:
        raise ValueError(f"Question must be one of {QUERIES} (got {query!r}).")
    return _HANDLERS[distribution](query, _Args(n, p, rate, k, a, b))
