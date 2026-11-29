"""Simulation of the labor market chain (Topics 11-13 and Monte Carlo convergence).

- Topic 13: pseudo-random numbers from numpy's PCG64 generator with a fixed seed, and
  inverse transform sampling: draw U ~ Uniform(0, 1) and pick the first state whose
  cumulative probability is greater than U.
- Topic 12: Law of Large Numbers (running averages) and why there is no "compensation".
- Topic 11: Central Limit Theorem with averages over many simulated people.
- Monte Carlo error falls like 1 / sqrt(n).

All functions take the random generator as an argument, so results are reproducible.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from markov_labor import SEED, STATES
from markov_labor import linalg, markov

UNEMPLOYED: int = STATES.index("U")


# ---------------------------------------------------------------------------
# Topic 13: randomness
# ---------------------------------------------------------------------------

def make_rng(seed: int = SEED) -> np.random.Generator:
    """A PCG64 random generator. Same seed -> same sequence of numbers."""
    return np.random.Generator(np.random.PCG64(seed))


def inverse_transform(uniforms: np.ndarray, prob_rows: np.ndarray) -> np.ndarray:
    """Inverse transform sampling, one draw per row.

    For each row of probabilities, build the cumulative sums (the CDF) and return the
    number of cumulative values that are <= u. Example: row [0.95, 0.02, 0.03] has
    cumulative [0.95, 0.97, 1.0]; u = 0.96 -> index 1.
    """
    cumulative = np.cumsum(np.asarray(prob_rows, dtype=float), axis=1)
    index = (np.asarray(uniforms)[:, None] >= cumulative).sum(axis=1)
    return np.minimum(index, cumulative.shape[1] - 1)  # guard against rounding at u ~ 1


def sample_states(probabilities: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw n independent states from a probability vector (inverse transform)."""
    p = linalg.validate_probability_vector(probabilities)
    return inverse_transform(rng.random(n), np.broadcast_to(p, (n, p.size)))


def simulate_paths(
    P: np.ndarray, pi0: np.ndarray, n_people: int, months: int, rng: np.random.Generator
) -> np.ndarray:
    """Simulate n_people independent people for `months` steps.

    Returns integer states with shape (n_people, months + 1); column 0 is the start.
    """
    P = linalg.validate_stochastic_matrix(P)
    paths = np.empty((n_people, months + 1), dtype=np.int8)
    paths[:, 0] = sample_states(pi0, n_people, rng)
    for t in range(months):
        paths[:, t + 1] = inverse_transform(rng.random(n_people), P[paths[:, t]])
    return paths


def count_transitions(paths: np.ndarray, n_states: int = len(STATES)) -> np.ndarray:
    """Count every move i -> j inside the simulated paths (a 3 x 3 count table)."""
    before = paths[:, :-1].ravel().astype(int)
    after = paths[:, 1:].ravel().astype(int)
    counts = np.zeros((n_states, n_states))
    np.add.at(counts, (before, after), 1)
    return counts


# ---------------------------------------------------------------------------
# Topic 12: Law of Large Numbers
# ---------------------------------------------------------------------------

def running_share(path: np.ndarray, state: int) -> np.ndarray:
    """Running average of 1{X_t = state}: share of months 0..t spent in that state."""
    hits = (np.asarray(path) == state).astype(float)
    return np.cumsum(hits) / np.arange(1, hits.size + 1)


def stay_probability_after_streak(path: np.ndarray, state: int, streak: int) -> tuple[float, int]:
    """After `streak` months in a row in `state`, how often is the next month the same state?

    Returns (share, number of cases). In a Markov chain the answer is P[state, state] for
    ANY streak length: a long streak does not make a change "due" (gambler's fallacy).
    """
    in_state = np.asarray(path) == state
    window = np.lib.stride_tricks.sliding_window_view(in_state[:-1], streak).all(axis=1)
    nxt = in_state[streak:]
    cases = int(window.sum())
    if cases == 0:
        return float("nan"), 0
    return float(nxt[window].mean()), cases


# ---------------------------------------------------------------------------
# Topic 11: Central Limit Theorem
# ---------------------------------------------------------------------------

def clt_sample_means(
    P: np.ndarray, pi0: np.ndarray, n_people: int, months: int, repeats: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Repeat `repeats` times: simulate n_people for `months` months and take the average
    share of months spent unemployed. Returns one sample mean per repeat.

    The CLT says these means look Normal, with spread ~ sigma / sqrt(n_people).
    """
    paths = simulate_paths(P, pi0, n_people * repeats, months, rng)
    per_person = (paths[:, 1:] == UNEMPLOYED).mean(axis=1)
    return per_person.reshape(repeats, n_people).mean(axis=1)


# ---------------------------------------------------------------------------
# Topic 8 by simulation
# ---------------------------------------------------------------------------

def simulate_unemployment_durations(
    P: np.ndarray, n_people: int, rng: np.random.Generator
) -> np.ndarray:
    """Start n_people in U and count the months until each one leaves U (E or N)."""
    P = linalg.validate_stochastic_matrix(P)
    durations = np.zeros(n_people, dtype=int)
    active = np.ones(n_people, dtype=bool)
    state = np.full(n_people, UNEMPLOYED)
    while active.any():
        durations[active] += 1
        idx = np.flatnonzero(active)
        state[idx] = inverse_transform(rng.random(idx.size), P[state[idx]])
        active[idx] = state[idx] == UNEMPLOYED
    return durations


# ---------------------------------------------------------------------------
# Monte Carlo convergence
# ---------------------------------------------------------------------------

def monte_carlo_error(
    P: np.ndarray, pi0: np.ndarray, run_sizes: list[int], months: int, repeats: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Estimate the share unemployed after `months` with n simulated people, many times.

    For each n: the average estimate, the root mean squared error against the exact
    matrix answer pi(0) P^t, and the theory standard error sqrt(p (1 - p) / n).
    """
    exact = markov.distribution_path(pi0, P, months)[-1][UNEMPLOYED]
    rows = []
    for n in run_sizes:
        paths = simulate_paths(P, pi0, n * repeats, months, rng)
        estimates = (paths[:, -1] == UNEMPLOYED).reshape(repeats, n).mean(axis=1)
        rows.append({
            "n": n,
            "estimate_mean": float(estimates.mean()),
            "rmse": float(np.sqrt(np.mean((estimates - exact) ** 2))),
            "theory_se": float(np.sqrt(exact * (1 - exact) / n)),
        })
    return pd.DataFrame(rows)
