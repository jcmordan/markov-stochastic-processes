"""Plain-language answers for the probability web app.

`answer(...)` is a pure function: plain inputs (percent, whole workers, a question in words) in,
a headline sentence, the math details and a chart out. It reuses `calculator.calculate` for the
numbers and `plots.plot_calculator` for the chart, and it never needs Gradio. Bad input becomes
one plain "Input error:" line, never a traceback.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

from matplotlib.figure import Figure

from markov_labor import calculator as calc
from markov_labor import plots
from markov_labor import random_vars as rv

JOBS, TIME = "jobs", "time"
SCENARIOS: tuple[str, ...] = (JOBS, TIME)
DEFAULT_METHOD: dict[str, str] = {JOBS: "binomial", TIME: "geometric"}
METHODS: dict[str, tuple[str, ...]] = {JOBS: ("binomial", "poisson", "normal"), TIME: ("geometric", "exponential")}

PERCENT = 100.0
NO_CHANCE_BELOW = 1e-6  # under this the headline says "less than 1 in a million"
ALMOST_CERTAIN_FROM = 0.995
ONE_IN_N_BELOW = 0.5  # from here on the headline says "about X in 10"
TENTHS = 10
MIN_PERCENT_SHOWN = 1e-4  # smallest percent printed as a number in a legend
SIGNIFICANT_DIGITS = 3

WORKERS_MESSAGE = f"The number of workers must be a whole number between 1 and {calc.MAX_TRIALS:,}."
JOB_CHANCE_MESSAGE = "The monthly chance of losing the job must be between 0% and 100%."
EXIT_CHANCE_MESSAGE = "The monthly chance of finding work must be above 0% and at most 100%."
CONTINUOUS_CHANCE_MESSAGE = "The monthly chance of finding work must be less than 100% for continuous time."
QUICK_CHANCE_MESSAGE = "The quick estimate needs a monthly chance above 0%."
BELL_CHANCE_MESSAGE = "The bell-curve estimate needs a monthly chance above 0% and below 100%."
TOO_MANY_MESSAGE = "Too many expected job losses for the quick estimate; use Exact."
TOO_SMALL_MESSAGE = "That monthly chance is too small for continuous time."
FROM_TO_MESSAGE = '"From" must not be larger than "to".'
QUESTION_MESSAGE = "Choose one of the questions in the list."
SCENARIO_MESSAGE = "Choose one of the scenarios in the list."
MAX_MONTHS = 1_200  # 100 years: far beyond any real wait, and keeps the chart range finite
JOB_RANGE = f"a whole number from 0 to {calc.MAX_TRIALS:,}"
MONTH_RANGE = f"a whole number from 1 to {MAX_MONTHS:,}"
TIME_RANGE = f"between 0 and {MAX_MONTHS:,}"
JOB_POINT_MESSAGE = f"The number of job losses must be {JOB_RANGE}."
MONTH_POINT_MESSAGE = f"The month must be {MONTH_RANGE}."
TIME_POINT_MESSAGE = f"The number of months must be {TIME_RANGE}."
MIN_EXIT_PERCENT = 1e-4  # smallest monthly chance of finding work that is accepted (a mean wait of 1e6 months)
TINY_EXIT_MESSAGE = f"The monthly chance of finding work is too small to calculate (use at least {MIN_EXIT_PERCENT}%)."
TOO_EXTREME_MESSAGE ="That number is too large or too small to calculate."
CURVE_HEIGHT_LABEL = "Relative likelihood (curve height)"  # a density height is not a chance
CHANCE_LABEL = "Chance"

# Messages of `calculator` mapped by their start (the subject of the problem) to a plain sentence.
_PLAIN_ERRORS: tuple[tuple[str, str], ...] = (
    ("n must", WORKERS_MESSAGE),
    ("p must", "The monthly chance must be between 0% and 100%."),
    ("λ must be at least", TOO_SMALL_MESSAGE),
    ("λ must be at most", TOO_MANY_MESSAGE),
    ("λ must", "The expected number must be above 0."),
    ("a must be less", FROM_TO_MESSAGE),
    ("a must", '"From" is not a valid number.'),
    ("b must", '"To" is not a valid number.'),
    ("k must", "The number you asked about is not valid."),
    ("x must", "The number of months you asked about is not valid."),
    ("The Normal approximation needs", BELL_CHANCE_MESSAGE),
)


class AppAnswer(NamedTuple):
    """What the page shows for one question: headline, math details (Markdown) and the chart."""

    headline: str
    math: str
    figure: Figure | None


class _InputError(ValueError):
    """A plain-language input problem found before the calculator runs."""


@dataclass(frozen=True)
class _Question:
    """The checked inputs of one question (percent already turned into a fraction)."""

    scenario: str
    method: str
    query: str
    workers: int
    chance: float
    k: float
    a: float
    b: float


# ---------------------------------------------------------------------------
# Wording
# ---------------------------------------------------------------------------

def _fmt(value: float) -> str:
    return f"{int(value):,}" if float(value).is_integer() else f"{value:.4g}"


def _plural(value: float, word: str) -> str:
    return f"{_fmt(value)} {word}" + ("" if value == 1 else "s")


def percent_text(probability: float) -> str:
    """'7.92%' (3 significant digits); a value under 0.0001% is named, never printed as 1e-06."""
    if probability == 0:
        return "0%"
    if probability * PERCENT < MIN_PERCENT_SHOWN * 0.99:
        return f"under {MIN_PERCENT_SHOWN}%"
    return f"{probability * PERCENT:.{SIGNIFICANT_DIGITS}g}%"


def headline_text(probability: float) -> str:
    """The one-line answer for a probability, in words an executive reads at a glance."""
    if probability == 0:
        return "No chance (0%)"
    if probability < NO_CHANCE_BELOW:
        return "Less than 1 in a million"
    if probability >= ALMOST_CERTAIN_FROM:
        return "Almost certain (over 99.5%)"
    if probability < ONE_IN_N_BELOW:
        return f"About a {percent_text(probability)} chance (roughly 1 in {round(1 / probability):,})"
    tenths = round(probability * TENTHS)
    odds = "nearly every time" if tenths >= TENTHS else f"about {tenths} in {TENTHS}"
    return f"About a {percent_text(probability)} chance ({odds})"


def _region(q: _Question) -> str:
    """The asked region in words, e.g. '20 or more lose their job'."""
    k, a, b = _fmt(q.k), _fmt(q.a), _fmt(q.b)
    if q.scenario == JOBS:
        return {"equal": f"exactly {k} lose their job", "at_most": f"{k} or fewer lose their job",
                "at_least": f"{k} or more lose their job",
                "between": f"between {a} and {b} lose their job"}[q.query]
    months = _plural(q.k, "month")
    return {"equal": f"finds work in exactly month {k}", "at_most": f"finds work within {months}",
            "at_least": f"takes {months} or more to find work",
            "between": f"finds work between month {a} and month {b}"}[q.query]


def _sentence(q: _Question) -> str:
    if q.scenario == JOBS:
        return f"Out of {_plural(q.workers, 'worker')}, the chance that {_region(q)} next month."
    return f"For one unemployed person, the chance that this person {_region(q)}."


def _headline(q: _Question, probability: float) -> str:
    if q.method == "exponential" and q.query == "equal":
        return ("## The chance of one exact instant is practically zero\n\n"
                'In continuous time, ask "within" some months or "between" two months instead.')
    return f"## {headline_text(probability)}\n\n{_sentence(q)}"


def _math_details(q: _Question, result: calc.CalculatorResult) -> str:
    lines = [f"- Model: {result.title}", f"- Question: {result.event}",
             f"- E = {result.mean:.4g}", f"- Var = {result.variance:.4g}", f"- σ = {result.sd:.4g}",
             f"- Formula: {result.formula}", f"- Probability: {calc.format_probability(result.probability)}"]
    if result.exact_binomial is not None:
        lines.append(f"- Exact Binomial: {calc.format_probability(result.exact_binomial)}")
    lines += [f"- Warning: {text}" for text in (result.warning,) if text]
    lines += [f"- Note: {text}" for text in (result.note,) if text]
    return "**Show the math**\n\n" + "\n".join(lines)


def _figure(q: _Question, result: calc.CalculatorResult) -> Figure:
    jobs = q.scenario == JOBS
    region = _region(q)
    return plots.plot_calculator(
        result,
        title=(f"Out of {_plural(q.workers, 'worker')}: chance of each number of job losses" if jobs
               else "Months until an unemployed person finds work"),
        xlabel="Number of workers who lose their job" if jobs else "Months until finding work",
        ylabel=CHANCE_LABEL if result.kind == calc.DISCRETE else CURVE_HEIGHT_LABEL,
        region_label=f"{region[0].upper()}{region[1:]} ({percent_text(result.probability)})")


# ---------------------------------------------------------------------------
# Input checks (plain messages first; the calculator checks stay as a second net)
# ---------------------------------------------------------------------------

def number(value: float | None, message: str) -> float:
    """The value as a float; None, bool, text, NaN and infinity raise a ValueError with `message`."""
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise _InputError(message)
    return float(value)


def whole(value: float | None, message: str, minimum: int, maximum: float = math.inf) -> int:
    """The value as a whole number from `minimum` to `maximum`; anything else raises a ValueError with `message`."""
    checked = number(value, message)
    if not (checked.is_integer() and minimum <= checked <= maximum):
        raise _InputError(message)
    return int(checked)


def _chance(method: str, scenario: str, pct: float | None) -> float:
    """Percent typed in the page -> fraction, checked for the scenario and the method."""
    message = JOB_CHANCE_MESSAGE if scenario == JOBS else EXIT_CHANCE_MESSAGE
    value = number(pct, message)
    if scenario == JOBS and not 0 <= value <= PERCENT:
        raise _InputError(message)
    if scenario == TIME and not 0 < value <= PERCENT:
        raise _InputError(message)
    if scenario == TIME and value < MIN_EXIT_PERCENT:  # 1 / p^2 would underflow to a division by zero
        raise _InputError(TINY_EXIT_MESSAGE)
    if method == "poisson" and value == 0:
        raise _InputError(QUICK_CHANCE_MESSAGE)
    if method == "normal" and not 0 < value < PERCENT:
        raise _InputError(BELL_CHANCE_MESSAGE)
    if method == "exponential" and value >= PERCENT:
        raise _InputError(CONTINUOUS_CHANCE_MESSAGE)
    return value / PERCENT


def _point_message(label: str, range_text: str, plain: str) -> str:
    return f'"{label}" must be {range_text}.' if label else plain


def _point(method: str, scenario: str, value: float | None, label: str) -> float:
    """One point: k (label '') or the 'from' / 'to' ends of 'between'. Every point has an upper limit."""
    if scenario == JOBS:
        message = _point_message(label, JOB_RANGE, JOB_POINT_MESSAGE)
        return float(whole(value, message, 0, calc.MAX_TRIALS))
    if method == "exponential":
        return _continuous_point(value, label)
    message = _point_message(label, MONTH_RANGE, MONTH_POINT_MESSAGE)
    return float(whole(value, message, 1, MAX_MONTHS))


def _continuous_point(value: float | None, label: str) -> float:
    message = _point_message(label, TIME_RANGE, TIME_POINT_MESSAGE)
    months = number(value, message)
    if not 0 <= months <= MAX_MONTHS:
        raise _InputError(message)
    return months


def _check(scenario: str, method: str, query: str, workers: float | None, chance_pct: float | None,
           k: float | None, a: float | None, b: float | None) -> _Question:
    """Check every plain input and return the question with the percent turned into a fraction."""
    if scenario not in SCENARIOS:
        raise _InputError(SCENARIO_MESSAGE)
    if query not in calc.QUERIES:
        raise _InputError(QUESTION_MESSAGE)
    method = method if method in METHODS[scenario] else DEFAULT_METHOD[scenario]
    n = whole(workers, WORKERS_MESSAGE, 1, calc.MAX_TRIALS) if scenario == JOBS else 1
    chance = _chance(method, scenario, chance_pct)
    if method == "poisson" and n * chance > calc.MAX_RATE:
        raise _InputError(TOO_MANY_MESSAGE)
    points = {"k": 0.0, "a": 0.0, "b": 0.0}
    if query == "between":
        points["a"] = _point(method, scenario, a, "From")
        points["b"] = _point(method, scenario, b, "To")
        if points["a"] > points["b"]:
            raise _InputError(FROM_TO_MESSAGE)
    else:
        points["k"] = _point(method, scenario, k, "")
    return _Question(scenario, method, query, n, chance, **points)


def plain_error(message: str) -> str:
    """Map a `calculator` ValueError text to a plain sentence (unknown texts pass through)."""
    for start, plain in _PLAIN_ERRORS:
        if message.startswith(start):
            return plain
    return message


# ---------------------------------------------------------------------------
# The handler
# ---------------------------------------------------------------------------

def _calculate(q: _Question) -> calc.CalculatorResult:
    points = {"k": q.k, "a": q.a, "b": q.b}
    if q.method in ("binomial", "normal"):
        return calc.calculate(q.method, q.query, n=q.workers, p=q.chance, **points)
    if q.method == "poisson":
        return calc.calculate("poisson", q.query, rate=q.workers * q.chance, **points)
    if q.method == "geometric":
        return calc.calculate("geometric", q.query, p=q.chance, **points)
    return calc.calculate("exponential", q.query, rate=rv.exponential_rate(q.chance), **points)


def answer(scenario: str, method: str, question: str, workers: float | None, chance_pct: float | None,
           k: float | None, a: float | None, b: float | None) -> AppAnswer:
    """Answer one question in plain words: (headline, math details, chart).

    `scenario` is JOBS or TIME; `method` one of METHODS[scenario] (another value uses the scenario's
    default); `question` one of calculator.QUERIES. `chance_pct` is a percent (1.41 means 1.41%).
    On bad input returns ("Input error: ...", "", None); it never raises ValueError or OverflowError.
    """
    try:
        q = _check(scenario, method, question, workers, chance_pct, k, a, b)
        result = _calculate(q)
        return AppAnswer(_headline(q, result.probability), _math_details(q, result), _figure(q, result))
    except _InputError as error:
        return AppAnswer(f"Input error: {error}", "", None)
    except ValueError as error:
        return AppAnswer(f"Input error: {plain_error(str(error))}", "", None)
    except (OverflowError, ZeroDivisionError):  # last guard: a number so extreme that floats or the chart range break
        return AppAnswer(f"Input error: {TOO_EXTREME_MESSAGE}", "", None)
