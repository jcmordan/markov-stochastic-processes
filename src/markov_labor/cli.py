"""Command line interface for the labor market Markov model.

    python -m markov_labor periods
    python -m markov_labor fit --period normal
    python -m markov_labor forecast --period normal --start 2020-02 --months 12
    python -m markov_labor simulate --people 10000 --months 12 --start-state U --seed 8515
    python -m markov_labor sensitivity --from E --to U --factors 0.8 0.9 1 1.1 1.2

To rebuild the paper and slides use: python -m markov_labor.report
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from markov_labor import SEED, STATE_NAMES, STATES
from markov_labor import data as data_mod
from markov_labor import linalg, markov, simulation

MIXING_THRESHOLD: float = 0.01
STATIONARY_AGREEMENT_TOL: float = 1e-10
DEFAULT_FACTORS: tuple[float, ...] = (0.8, 0.9, 1.0, 1.1, 1.2)
DEFAULT_PEOPLE: int = 10_000
DEFAULT_MONTHS: int = 12
DECIMALS: int = 4


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive whole number, got {text}")
    return value


def _fit(period_key: str) -> markov.PeriodModel:
    return markov.fit_period(data_mod.load_snapshot(), data_mod.PERIODS[period_key])


def _format_matrix(P: np.ndarray) -> str:
    header = "from\\to " + "".join(f"{s:>10}" for s in STATES)
    rows = [f"{s:>7} " + "".join(f"{v:>10.{DECIMALS}f}" for v in P[i]) for i, s in enumerate(STATES)]
    return "\n".join([header, *rows])


def _format_vector(v: np.ndarray) -> str:
    return "  ".join(f"{s}={x:.{DECIMALS}f}" for s, x in zip(STATES, v))


def _one_hot(state: str) -> np.ndarray:
    pi0 = np.zeros(len(STATES))
    pi0[STATES.index(state)] = 1.0
    return pi0


# ---------------------------------------------------------------------------
# Commands (each returns an exit code)
# ---------------------------------------------------------------------------

def cmd_periods(_: argparse.Namespace) -> int:
    for key, period in data_mod.PERIODS.items():
        end = period.end.strftime("%Y-%m") if period.end is not None else "latest"
        print(f"{key:<9} {period.label:<28} {period.start:%Y-%m} to {end}")
    return 0


def cmd_fit(args: argparse.Namespace) -> int:
    model = _fit(args.period)
    P, pi = model.P, model.stationary
    is_regular, k = markov.regularity(P)
    pi_system = markov.stationary_by_linear_system(P)
    gap = float(np.max(np.abs(pi - pi_system)))
    agree = "both methods agree" if gap < STATIONARY_AGREEMENT_TOL else "METHODS DISAGREE"

    print(f"{model.period.label}: {model.flows.months_used} months used, "
          f"{model.flows.months_skipped} skipped")
    print(f"\nTransition matrix P (row-stochastic: {linalg.is_stochastic_matrix(P)})")
    print(_format_matrix(P))
    print(f"\nRegular: {'yes, all entries of P^' + str(k) + ' > 0' if is_regular else 'no'}")
    print(f"Stationary pi: {_format_vector(pi)}  ({agree}, max gap {gap:.1e})")
    print(f"|lambda_2| = {markov.second_eigenvalue_modulus(P):.{DECIMALS}f}, "
          f"mixing time (TV < {MIXING_THRESHOLD}) = {markov.mixing_time(P, MIXING_THRESHOLD)} months")
    print(f"Long-run unemployment rate = {markov.unemployment_rate(pi):.2%}")
    return 0


def cmd_forecast(args: argparse.Namespace) -> int:
    df = data_mod.load_snapshot()
    model = markov.fit_period(df, data_mod.PERIODS[args.period])
    start = pd.Timestamp(args.start)
    end = start + pd.DateOffset(months=args.months)
    table = markov.forecast_vs_actual(df, model.P, start, end)
    print(f"Forecast with P from {model.period.label}, starting from the real shares of {start:%Y-%m}")
    print(f"{'month':<9}{'model':>9}{'real':>9}")
    for month, row in table.iterrows():
        real = "n/a" if pd.isna(row.actual_rate) else f"{row.actual_rate:.2%}"
        print(f"{month:%Y-%m}  {row.predicted_rate:>7.2%}{real:>9}")
    return 0


def cmd_simulate(args: argparse.Namespace) -> int:
    P = _fit(args.period).P
    pi0 = _one_hot(args.start_state)
    rng = simulation.make_rng(args.seed)
    paths = simulation.simulate_paths(P, pi0, args.people, args.months, rng)

    exact = pi0 @ linalg.matrix_power(P, args.months)
    simulated = np.bincount(paths[:, -1], minlength=len(STATES)) / args.people
    std_error = np.sqrt(exact * (1 - exact) / args.people)
    P_hat = markov.estimate_transition_matrix(simulation.count_transitions(paths))

    print(f"Monte Carlo: {args.people} people, {args.months} months, all start in "
          f"{STATE_NAMES[args.start_state]}, seed {args.seed} (PCG64, inverse transform)")
    print(f"Exact     pi(0) P^{args.months}: {_format_vector(exact)}")
    print(f"Simulated share:     {_format_vector(simulated)}")
    print(f"Max |simulated - exact| = {np.max(np.abs(simulated - exact)):.{DECIMALS}f}  "
          f"(theory std. error up to {np.max(std_error):.{DECIMALS}f})")
    print(f"Max |P re-estimated from simulated moves - P| = {np.max(np.abs(P_hat - P)):.{DECIMALS}f}")
    return 0


def cmd_sensitivity(args: argparse.Namespace) -> int:
    P = _fit(args.period).P
    table = markov.sensitivity_table(P, args.from_state, args.to_state, args.factors)
    print(f"Sensitivity of the long run to P[{args.from_state}->{args.to_state}]")
    print(f"{'factor':>7}{'P_ij':>9}" + "".join(f"{'pi_' + s:>9}" for s in STATES) + f"{'u rate':>9}")
    for _, row in table.iterrows():
        pis = "".join(f"{row['pi_' + s]:>9.{DECIMALS}f}" for s in STATES)
        print(f"{row.factor:>7.2f}{row.probability:>9.{DECIMALS}f}{pis}{row.unemployment_rate:>9.2%}")
    return 0


# ---------------------------------------------------------------------------
# Parser and entry point
# ---------------------------------------------------------------------------

def _add_period(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--period", choices=list(data_mod.PERIODS), default="normal",
                        help="period used to estimate P (default: normal)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m markov_labor",
        description="Markov chain model of US labor market flows (E, U, N).",
        epilog="Build the paper and slides with: python -m markov_labor.report")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("periods", help="list the periods").set_defaults(run=cmd_periods)

    fit = sub.add_parser("fit", help="estimate P, check regularity, find the stationary pi")
    _add_period(fit)
    fit.set_defaults(run=cmd_fit)

    forecast = sub.add_parser("forecast", help="pi(t) = pi(0) P^t vs the real unemployment rate")
    _add_period(forecast)
    forecast.add_argument("--start", default="2020-02", help="first month, YYYY-MM (default: 2020-02)")
    forecast.add_argument("--months", type=_positive_int, default=DEFAULT_MONTHS)
    forecast.set_defaults(run=cmd_forecast)

    simulate = sub.add_parser("simulate", help="Monte Carlo paths vs the exact matrix result")
    _add_period(simulate)
    simulate.add_argument("--people", type=_positive_int, default=DEFAULT_PEOPLE)
    simulate.add_argument("--months", type=_positive_int, default=DEFAULT_MONTHS)
    simulate.add_argument("--start-state", choices=STATES, default="U")
    simulate.add_argument("--seed", type=int, default=SEED)
    simulate.set_defaults(run=cmd_simulate)

    sensitivity = sub.add_parser("sensitivity", help="change one probability, see the long run move")
    _add_period(sensitivity)
    sensitivity.add_argument("--from", dest="from_state", choices=STATES, default="E")
    sensitivity.add_argument("--to", dest="to_state", choices=STATES, default="U")
    sensitivity.add_argument("--factors", type=float, nargs="+", default=list(DEFAULT_FACTORS))
    sensitivity.set_defaults(run=cmd_sensitivity)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except (ValueError, KeyError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
