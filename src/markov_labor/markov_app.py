"""Plain-language Markov answers for the probability web app.

`answer_markov(...)` is a pure function: a scenario, today's status, months and a period in, a headline
sentence, the math details and a chart out. The two fitted matrices are passed in; this module never loads
data and never needs a web framework. Bad input becomes one plain "Input error:" line, never a traceback.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
from matplotlib.figure import Figure

from markov_labor import STATE_NAMES, STATES, data, markov, plots
from markov_labor.calculator_app import SCENARIO_MESSAGE, AppAnswer, headline_text, percent_text, whole

SCENARIO_N_MONTHS = "Where will a worker be in N months?"
SCENARIO_LONG_RUN = "What does the job market look like in the long run?"
MARKOV_SCENARIOS: tuple[str, ...] = (SCENARIO_N_MONTHS, SCENARIO_LONG_RUN)

# (words shown on the page, key used inside the code)
STATUS_CHOICES: tuple[tuple[str, str], ...] = tuple((STATE_NAMES[s], s) for s in STATES)
PERIOD_CHOICES: tuple[tuple[str, str], ...] = (("Normal years", "normal"), ("COVID shock", "covid"))
_PERIOD_NAMES: dict[str, str] = {key: name for name, key in PERIOD_CHOICES}
_RULES_WORDS: dict[str, str] = {"normal": "normal-years", "covid": "COVID-shock"}

STATUS_LABEL = "Today's status"
MONTHS_LABEL = "Months from now"
PERIOD_LABEL = "Which rules?"

MIN_MONTHS = 1
MAX_MARKOV_MONTHS = 120  # the same range as the Topic 15 and 19 sliders
DEFAULT_MARKOV_MONTHS = 6
MONTHS_MESSAGE = f"The number of months must be a whole number from {MIN_MONTHS} to {MAX_MARKOV_MONTHS}."
STATUS_MESSAGE = "Choose today's status from the list."
PERIOD_MESSAGE = "Choose Normal years or COVID shock."
NO_MATRICES_MESSAGE = "The matrices for this question are not available."

# The status a reader most wants to know about, given today's status.
_HEADLINE_TARGET: dict[str, str] = {"E": "U", "U": "E", "N": "E"}
MATRIX_DECIMALS = 4
CHANCE_LABEL = "Chance"
SHARE_LABEL = "Share of adults"


def _start_vector(status: str) -> np.ndarray:
    """The start vector of a worker who is in `status` today: 1 for that status, 0 for the others."""
    start = np.zeros(len(STATES))
    start[STATES.index(status)] = 1.0
    return start


def status_chances(status: str, months: int, P: np.ndarray) -> np.ndarray:
    """Chance of each status (E, U, N) after `months` months, for a worker in `status` today (Topic 19)."""
    return markov.distribution_path(_start_vector(status), P, months)[-1]


def long_run_shares(P: np.ndarray) -> np.ndarray:
    """Long-run share of adults in each status (E, U, N): the stationary distribution of P."""
    return markov.stationary_by_eigenvector(P)


# ---------------------------------------------------------------------------
# Wording
# ---------------------------------------------------------------------------

def _lower(status: str) -> str:
    """A status name inside a sentence: 'employed', 'not in the labor force'."""
    return STATE_NAMES[status].lower()


def _months_text(months: int) -> str:
    return f"{months} month" + ("" if months == 1 else "s")


def _comparison(period: str, value: float) -> str:
    return f"With {_RULES_WORDS[period]} rules: about {percent_text(value)}."


def _matrix_text(P: np.ndarray) -> str:
    rows = ["  ".join(f"{v:.{MATRIX_DECIMALS}f}" for v in row) for row in P]
    return "```\n" + "\n".join(rows) + "\n```"


def _vector_text(vector: np.ndarray) -> str:
    return ", ".join(f"{v:.{MATRIX_DECIMALS}f}" for v in vector)


def _bar_figure(values: np.ndarray, title: str, ylabel: str) -> Figure:
    return plots.plot_pmf(values, title, ylabel=ylabel, tick_labels=[STATE_NAMES[s] for s in STATES],
                          bar_labels=[percent_text(float(v)) for v in values],
                          size=plots.WIDE, percent_axis=True)  # same shape as the calculator chart


# ---------------------------------------------------------------------------
# Input checks
# ---------------------------------------------------------------------------

def _matrix_for(period: str, matrices: Mapping[str, np.ndarray] | None) -> np.ndarray:
    if not matrices:
        raise ValueError(NO_MATRICES_MESSAGE)
    if not isinstance(period, str) or period not in _PERIOD_NAMES:
        raise ValueError(PERIOD_MESSAGE)
    if period not in matrices:
        raise ValueError(NO_MATRICES_MESSAGE)
    return matrices[period]


def _other_period(period: str, matrices: Mapping[str, np.ndarray]) -> str | None:
    """The period to compare with, or None when its matrix was not passed in."""
    other = next(key for key in _PERIOD_NAMES if key != period)
    return other if other in matrices else None


def _check_status(status: str) -> str:
    if status not in STATES:
        raise ValueError(STATUS_MESSAGE)
    return status


# ---------------------------------------------------------------------------
# The two answers
# ---------------------------------------------------------------------------

def _n_months_answer(status: str, months: int, period: str, matrices: Mapping[str, np.ndarray]) -> AppAnswer:
    P = _matrix_for(period, matrices)
    row = status_chances(status, months, P)
    target = _HEADLINE_TARGET[status]
    word = "employed" if target == "E" else "unemployed"
    lines = [f"## {headline_text(float(row[STATES.index(target)]))}",
             f"If {_lower(status)} today, the chance of being {word} in {_months_text(months)}, "
             f"with {_RULES_WORDS[period]} rules."]
    other = _other_period(period, matrices)
    if other is not None:
        other_row = status_chances(status, months, matrices[other])
        lines.append(_comparison(other, float(other_row[STATES.index(target)])))
    details = ["**Show the math**", f"- Rules: {data.PERIODS[period].label}",
               "- Matrix P (rows = today, columns = next month):", _matrix_text(P),
               f"- Start vector π(0) = ({_vector_text(_start_vector(status))})",
               f"- π(n) = π(0) Pⁿ, with n = {months}",
               f"- Result π({months}) = ({_vector_text(row)})"]
    title = f"If {_lower(status)} today: chances in {_months_text(months)} ({_PERIOD_NAMES[period]})"
    return AppAnswer("\n\n".join(lines), "\n\n".join(details), _bar_figure(row, title, CHANCE_LABEL))


def _long_run_answer(period: str, matrices: Mapping[str, np.ndarray]) -> AppAnswer:
    P = _matrix_for(period, matrices)
    shares = long_run_shares(P)
    rate = markov.unemployment_rate(shares)
    e, u, n = (percent_text(float(s)) for s in shares)
    lines = [f"## An unemployment rate of about {percent_text(rate)} in the long run",
             f"If {_RULES_WORDS[period]} rules continued, about {e} of adults would be employed, "
             f"{u} unemployed and {n} not in the labor force."]
    other = _other_period(period, matrices)
    if other is not None:
        lines.append(_comparison(other, markov.unemployment_rate(long_run_shares(matrices[other]))))
    details = ["**Show the math**", f"- Rules: {data.PERIODS[period].label}",
               "- Matrix P (rows = today, columns = next month):", _matrix_text(P),
               "- πP = π, Σπ = 1", f"- π = ({_vector_text(shares)})", "- rate = U / (E + U)"]
    title = f"Long-run shares of adults ({_PERIOD_NAMES[period]})"
    return AppAnswer("\n\n".join(lines), "\n\n".join(details), _bar_figure(shares, title, SHARE_LABEL))


def answer_markov(scenario: str, status: str, months: float | None, period: str,
                  matrices: Mapping[str, np.ndarray] | None) -> AppAnswer:
    """Answer one Markov question in plain words: (headline, math details, chart).

    `scenario` is SCENARIO_N_MONTHS or SCENARIO_LONG_RUN; `status` a key "E", "U" or "N" (the second
    item of STATUS_CHOICES); `period` "normal" or "covid"; `matrices` maps each period key to its 3 x 3 P.
    The long-run scenario ignores `status` and `months`. The matrices are never changed.
    On bad input returns ("Input error: ...", "", None); it never raises ValueError.
    """
    try:
        if scenario not in MARKOV_SCENARIOS:
            raise ValueError(SCENARIO_MESSAGE)
        if scenario == SCENARIO_LONG_RUN:
            return _long_run_answer(period, matrices)
        _matrix_for(period, matrices)  # matrices and period are checked before status and months
        checked = _check_status(status)
        return _n_months_answer(checked, whole(months, MONTHS_MESSAGE, MIN_MONTHS, MAX_MARKOV_MONTHS),
                                period, matrices)
    except ValueError as error:
        return AppAnswer(f"Input error: {error}", "", None)
