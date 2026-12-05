"""Tests for markov_labor.report.numbers: formatting and LaTeX macros from results.json."""
import re
from pathlib import Path

import pytest

from markov_labor.report import PAPER_DIR
from markov_labor.report import numbers as nb


@pytest.fixture(scope="module")
def numbers() -> dict[str, str]:
    return nb.build_numbers(nb.load_results())


@pytest.mark.parametrize("func, value, expected", [
    (nb.pct, 0.05789, "5.79%"),
    (nb.signed_pct, -0.0002, "-0.02%"),
    (nb.money, 4243.79, "$4,244"),
    (nb.num, 1093.71, "1,093.71"),
    (nb.sci, 5.62e-17, "5.6e-17"),
    (nb.month_name, "2020-04-01", "April 2020"),
])
def test_formatters(func, value, expected):
    assert func(value) == expected


@pytest.mark.parametrize("iso, expected", [
    ("2020-04-01", "abril de 2020"),
    ("1990-02-01", "febrero de 1990"),
    ("2026-12-01", "diciembre de 2026"),
])
def test_month_name_in_spanish(iso, expected):
    assert nb.month_name(iso, lang="es") == expected


def test_unknown_language_is_rejected():
    with pytest.raises(ValueError, match="language"):
        nb.month_name("2020-04-01", lang="fr")


def test_spanish_numbers_have_the_same_names_and_spanish_months(numbers):
    spanish = nb.build_numbers(nb.load_results(), lang="es")
    assert spanish.keys() == numbers.keys()
    assert spanish["RModelRateNormal"] == numbers["RModelRateNormal"]
    assert " de " in spanish["RDataFirst"] and spanish["RDataFirst"] != numbers["RDataFirst"]


def test_all_names_are_valid_latex_macros(numbers):
    assert numbers
    assert all(re.fullmatch(r"R[A-Za-z]+", name) for name in numbers)


def test_key_story_numbers_are_present(numbers):
    for name in ("RModelRateNormal", "RRealRateNormal", "RAprilForecast", "RAprilActual",
                 "RModelRateRecovery", "RFairPremium", "RLambdaNormal", "RPNormalEU"):
        assert name in numbers


def test_class_method_numbers_are_present_and_formatted(numbers):
    # Hypothesis tests (four steps), Bayes, Binomial/Poisson/Normal and the chi-square interval for sigma
    for name in ("RZIncome", "RZIncomeP", "RZCritTwo", "RZCritRight", "RIncomeCV", "RBayesE", "RBayesU",
                 "RBayesN", "RChiCritical", "RChiDof", "RZDuration", "RZDurationP", "RLosersWorkers",
                 "RLosersAtLeast", "RLosersMean", "RLosersVar", "RLosersBinom", "RLosersPoisson",
                 "RLosersNormal", "RLosersZ", "RLosersSd", "RCLTSigmaS", "RCLTSigmaLow", "RCLTSigmaHigh",
                 "RCLTSigmaTheory", "RCLTSigmaDof", "RStreakZMax", "RStreakPMin", "RCovidZ", "RCovidN"):
        assert name in numbers, name
    assert numbers["RZCritTwo"] == "1.96"
    assert numbers["RZCritRight"] == "1.645"
    assert numbers["RChiCritical"] == "9.49"
    assert numbers["RBayesE"].endswith("%")
    assert float(numbers["RCLTSigmaLow"]) < float(numbers["RCLTSigmaTheory"]) < float(numbers["RCLTSigmaHigh"])


def test_latex_escapes_percent_and_dollar():
    tex = nb.to_latex_macros({"RTest": "$5 and 5%"})
    assert r"\newcommand{\RTest}{\$5 and 5\%\xspace}" in tex


def test_missing_results_file_has_a_clear_message(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="Run all"):
        nb.load_results(tmp_path / "missing.json")


def test_every_macro_used_in_the_paper_is_defined(numbers):
    sources = list(PAPER_DIR.rglob("*.tex"))
    used = {m for path in sources for m in re.findall(r"\\(R[A-Z][A-Za-z]+)", path.read_text())}
    assert sources, "paper sources not found"
    assert used, "paper uses no generated numbers"
    assert used <= set(numbers), f"undefined: {sorted(used - set(numbers))}"
