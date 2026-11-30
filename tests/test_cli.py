"""Tests for the command line interface: python -m markov_labor <command>."""
import re

import pytest

from markov_labor.cli import main


def run(capsys, *argv: str) -> str:
    assert main(list(argv)) == 0
    return capsys.readouterr().out


def test_periods_lists_the_three_periods(capsys):
    out = run(capsys, "periods")
    for key in ("normal", "covid", "recovery"):
        assert key in out


def test_fit_shows_matrix_regularity_and_stationary(capsys):
    out = run(capsys, "fit", "--period", "normal")
    assert "Transition matrix P" in out
    assert "Regular: yes" in out
    assert "both methods agree" in out
    assert "Long-run unemployment rate" in out


def test_fit_rejects_unknown_period(capsys):
    with pytest.raises(SystemExit):
        main(["fit", "--period", "nope"])


def test_forecast_prints_one_row_per_month(capsys):
    out = run(capsys, "forecast", "--period", "normal", "--start", "2020-02", "--months", "3")
    rows = [line for line in out.splitlines() if re.match(r"^2020-0[2-5]", line)]
    assert len(rows) == 4  # start month + 3 steps


def test_forecast_with_bad_date_returns_error(capsys):
    assert main(["forecast", "--start", "not-a-date"]) == 1
    assert "Error" in capsys.readouterr().err


def test_simulate_is_reproducible_with_seed(capsys):
    args = ("simulate", "--people", "2000", "--months", "6", "--seed", "7")
    assert run(capsys, *args) == run(capsys, *args)


def test_simulate_matches_exact_distribution(capsys):
    out = run(capsys, "simulate", "--people", "20000", "--months", "12", "--start-state", "U")
    match = re.search(r"Max \|simulated - exact\| = ([0-9.]+)", out)
    assert match is not None
    assert float(match.group(1)) < 0.02


def test_simulate_rejects_non_positive_people(capsys):
    with pytest.raises(SystemExit):
        main(["simulate", "--people", "0"])


def test_sensitivity_has_one_row_per_factor(capsys):
    out = run(capsys, "sensitivity", "--factors", "0.9", "1.0", "1.1")
    rows = [line for line in out.splitlines() if re.match(r"^\s*(0\.9|1\.0|1\.1)0\b", line)]
    assert len(rows) == 3


def test_sensitivity_impossible_change_returns_error(capsys):
    assert main(["sensitivity", "--from", "E", "--to", "U", "--factors", "1000"]) == 1
    assert "Error" in capsys.readouterr().err
