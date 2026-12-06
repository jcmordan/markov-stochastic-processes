"""The Markov part of the web page that needs no web framework: starting inputs and what shows when.

Pure module: no Gradio import. `calculator_web` uses it to build and wire the page.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Protocol

import numpy as np

from markov_labor import STATES, markov_app

MARKOV_EXTRAS = ("question", "status", "months", "period", "advanced")  # the parts that show or hide


MATRIX_SHAPE_MESSAGE = "Each Markov matrix must be a 3 x 3 table of numbers."
_MATRIX_SIZE = len(STATES)


def _read_only_copy(matrix: np.ndarray) -> np.ndarray:
    """A read-only 3 x 3 numeric copy (one page default is shared by every visitor); ValueError otherwise."""
    copy = np.array(matrix, copy=True)
    if copy.shape != (_MATRIX_SIZE, _MATRIX_SIZE) or copy.dtype.kind not in "iuf":
        raise ValueError(MATRIX_SHAPE_MESSAGE)
    copy.setflags(write=False)
    return copy


@dataclass(frozen=True, eq=False)
class MarkovDefaults:
    """The two fitted matrices and the starting inputs of the Markov questions (matrices in, never data).

    The matrices are stored as read-only copies, so neither the caller's arrays nor the page defaults
    can be changed through each other.
    """

    matrices: Mapping[str, np.ndarray]  # period key ("normal", "covid") -> 3x3 transition matrix
    status: str = "E"
    months: int = markov_app.DEFAULT_MARKOV_MONTHS
    period: str = "normal"

    def __post_init__(self) -> None:
        frozen = {key: _read_only_copy(matrix) for key, matrix in self.matrices.items()}
        object.__setattr__(self, "matrices", frozen)


class HasMarkov(Protocol):
    """Anything with the optional Markov starting inputs (the page's `AppDefaults`)."""

    markov: MarkovDefaults | None


def markov_of(defaults: HasMarkov) -> MarkovDefaults:
    """The Markov starting inputs of `defaults.markov`; with none the page still opens and says matrices are missing."""
    return defaults.markov if defaults.markov is not None else MarkovDefaults({})


def markov_visibility(scenario: str) -> dict[str, bool]:
    """Which of question, status, months, rules and the method accordion show for the scenario."""
    markov = scenario in markov_app.MARKOV_SCENARIOS
    n_months = scenario == markov_app.SCENARIO_N_MONTHS
    return {"question": not markov, "status": n_months, "months": n_months, "period": markov,
            "advanced": not markov}


def markov_values(defaults: HasMarkov) -> tuple[str, int, str]:
    """The starting status, months and rules (what 'Reset' puts back)."""
    mk = markov_of(defaults)
    return mk.status, mk.months, mk.period
