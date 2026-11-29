"""markov_labor: Markov chains on the US job market (states E, U, N).

UASD EST-8515, Final Project 1, group Neural Minds (#5).
"""

STATES: tuple[str, ...] = ("E", "U", "N")
STATE_NAMES: dict[str, str] = {
    "E": "Employed",
    "U": "Unemployed",
    "N": "Not in the labor force",
}
SEED: int = 8515
PROB_TOL: float = 1e-9

__all__ = ["STATES", "STATE_NAMES", "SEED", "PROB_TOL"]
