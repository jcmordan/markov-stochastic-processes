"""Turn outputs/results.json into named, formatted numbers.

The same numbers feed the paper (as LaTeX macros like \\RNormalRate) and the slides
(as plain text), so a number is formatted in one place only.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from markov_labor import STATES
from markov_labor.exports import RESULTS_PATH

PERIOD_KEYS: tuple[str, ...] = ("normal", "covid", "recovery")
MACRO_NAME = re.compile(r"^R[A-Za-z]+$")
LETTERS = "ABCDE"  # LaTeX macro names cannot contain digits
LANGUAGES: tuple[str, ...] = ("en", "es")
SPANISH_MONTHS: tuple[str, ...] = ("enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
                                   "agosto", "septiembre", "octubre", "noviembre", "diciembre")


def check_language(lang: str) -> None:
    """Fail fast on a language we have no texts for."""
    if lang not in LANGUAGES:
        raise ValueError(f"Unknown language {lang!r}; use one of {LANGUAGES}.")


# ---------------------------------------------------------------------------
# Formatting helpers (return plain text; latex_escape adds LaTeX escapes)
# ---------------------------------------------------------------------------

def pct(value: float, digits: int = 2) -> str:
    """0.0579 -> '5.79%'."""
    return f"{value:.{digits}%}"


def signed_pct(value: float, digits: int = 2) -> str:
    """-0.0002 -> '-0.02%'."""
    return f"{value:+.{digits}%}"


def money(value: float, digits: int = 0) -> str:
    """4243.8 -> '$4,244'."""
    return f"${value:,.{digits}f}"


def num(value: float, digits: int = 2) -> str:
    """1093.71 -> '1,093.71'."""
    return f"{value:,.{digits}f}"


def sci(value: float, digits: int = 1) -> str:
    """5.55e-17 -> '5.6e-17'."""
    return f"{value:.{digits}e}"


def month_name(iso_date: str, lang: str = "en") -> str:
    """'2020-04-01' -> 'April 2020' (en) or 'abril de 2020' (es). No system locale needed."""
    check_language(lang)
    when = pd.Timestamp(iso_date)
    if lang == "es":
        return f"{SPANISH_MONTHS[when.month - 1]} de {when.year}"
    return f"{when:%B %Y}"


def load_results(path: Path = RESULTS_PATH) -> dict[str, Any]:
    """Read results.json written by the notebook."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the notebook (Run all) first.")
    return json.loads(path.read_text())


# ---------------------------------------------------------------------------
# Building the named numbers
# ---------------------------------------------------------------------------

def _by_period(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Records are in period order (normal, covid, recovery)."""
    return dict(zip(PERIOD_KEYS, records))


def _model_numbers(r: dict[str, Any], lang: str) -> dict[str, str]:
    out: dict[str, str] = {}
    stationary = _by_period(r["stationary"])
    long_run = _by_period(r["long_run_vs_real"])
    periods = _by_period(r["periods"])
    for key in PERIOD_KEYS:
        name = key.capitalize()
        for i, a in enumerate(STATES):
            out[f"RPi{name}{a}"] = pct(stationary[key][f"pi_{a}"])
            for j, b in enumerate(STATES):
                out[f"RP{name}{a}{b}"] = num(r["P"][key][i][j], 4)
        out[f"RLambda{name}"] = num(stationary[key]["|lambda_2|"], 3)
        out[f"RMix{name}"] = str(stationary[key]["months to 1%"])
        out[f"RRegularK{name}"] = str(stationary[key]["k"])
        out[f"RModelRate{name}"] = f"{long_run[key]['model long-run rate %']:.2f}%"
        out[f"RRealRate{name}"] = f"{long_run[key]['real average UNRATE %']:.2f}%"
        out[f"RRateDiff{name}"] = f"{long_run[key]['difference (pp)']:+.2f}"
        out[f"RMonths{name}"] = str(periods[key]["months used"])
        out[f"RSkipped{name}"] = str(periods[key]["empty months skipped"])
        out[f"RFirst{name}"] = month_name(periods[key]["first month"] + "-01", lang)
        out[f"RLast{name}"] = month_name(periods[key]["last month"] + "-01", lang)
    eigen = r["eigenvalues_normal"]
    out["RLambdaThreeNormal"] = num(eigen[2], 3)
    return out


def _story_numbers(r: dict[str, Any], lang: str) -> dict[str, str]:
    sens = r["sensitivity"]
    peak = r["monthly_e_to_u_peak"]
    return {
        "RDataFirst": month_name(r["data_first_month"], lang),
        "RDataLast": month_name(r["data_last_month"], lang),
        "RMonthsSkippedTotal": str(r["months_skipped_total"]),
        **{f"RGap{s}": signed_pct(r["flow_stock_median_gap"][s]) for s in STATES},
        "RAprilForecast": pct(r["covid_april_2020"]["forecast"], 1),
        "RAprilActual": pct(r["covid_april_2020"]["actual"], 1),
        "RPeakEU": pct(peak["value"]),
        "RPeakMonth": month_name(peak["month"], lang),
        "RSensLow": pct(sens[0]["unemployment_rate"]),
        "RSensBase": pct(sens[len(sens) // 2]["unemployment_rate"]),
        "RSensHigh": pct(sens[-1]["unemployment_rate"]),
        "RSensLowFactor": f"{(sens[0]['factor'] - 1):+.0%}",
        "RSensHighFactor": f"{(sens[-1]['factor'] - 1):+.0%}",
        "RChecksPassed": f"{sum(r['checks'].values())}/{len(r['checks'])}",
    }


def _random_variable_numbers(r: dict[str, Any], lang: str) -> dict[str, str]:
    spread = r["spread_table"]
    jensen = r["jensen_cap6"]
    return {
        "RPmfMonth": month_name(r["pmf_month"], lang),
        **{f"RPmf{s}": pct(r["pmf_real"][s]) for s in STATES},
        "RIncomeE": money(r["income_expectation"]),
        "RIncomeSample": money(r["income_sample_mean_100k"]),
        "RIncomeSigma": money(spread[0]["sigma"]),
        "RIndicatorE": num(spread[1]["E"], 4),
        "RIndicatorVar": num(spread[1]["Var"], 4),
        "RIndicatorSigma": num(spread[1]["sigma"], 4),
        "RTVar": num(spread[2]["Var"], 2),
        "RTSigma": num(spread[2]["sigma"], 2),
        "RQJobLoss": num(r["q_job_loss"], 4),
        "RPayout": money(r["expected_payout"]),
        "RFairPremium": money(r["fair_premium"], 2),
        "RExitP": num(r["exit_probability"], 4),
        "RETMonths": num(r["expected_duration_months"], 2),
        "RETWeeks": num(r["expected_duration_weeks"], 1),
        "RSimDuration": num(r["simulated_duration_mean"], 2),
        "RUempmean": num(r["uempmean_normal_weeks"], 1),
        "RExpRate": num(r["exponential_rate"], 4),
        "RExpMean": num(r["exponential_mean_months"], 2),
        "RJensenEG": money(jensen["E_g_T"]),
        "RJensenGE": money(jensen["g_E_T"]),
        "RJensenGap": pct(jensen["g_E_T"] / jensen["E_g_T"] - 1, 1),
        "RChiSq": num(r["chi2_n1000"], 1),
        "RChiP": sci(r["chi2_p_value"]),
        "RCramersV": num(r["cramers_v"], 3),
        "RIndepGap": num(r["independence_gap"], 1),
    }


def _simulation_numbers(r: dict[str, Any]) -> dict[str, str]:
    mc = r["monte_carlo"]
    clt_sizes = sorted(r["clt"], key=int)
    out = {
        "RSeed": str(r["seed"]),
        "RGenerator": r["generator"],
        "RMatmulDiff": sci(r["matmul_max_difference"]),
        "RLLNShare": num(r["lln_final_share"], 4),
        "RPiUNormal": num(r["pi_u_normal"], 4),
        "RMCnFirst": f"{mc[0]['n']:,}",
        "RMCnLast": f"{mc[-1]['n']:,}",
        "RMCRmseFirst": num(mc[0]["rmse"], 4),
        "RMCRmseLast": num(mc[-1]["rmse"], 4),
        "RMCRatio": num(mc[0]["rmse"] / mc[-1]["rmse"], 1),
        "RMCRatioTheory": num((mc[-1]["n"] / mc[0]["n"]) ** 0.5, 1),
    }
    for letter, size in zip(LETTERS, clt_sizes):
        out[f"RCLTn{letter}"] = size
        out[f"RCLTStd{letter}"] = num(r["clt"][size]["std"], 4)
    for letter, streak in zip(LETTERS, sorted(r["stay_after_streak"], key=int)):
        out[f"RStay{letter}"] = pct(r["stay_after_streak"][streak], 1)
    return out


def _class_method_numbers(r: dict[str, Any]) -> dict[str, str]:
    """Hypothesis tests, Bayes, Binomial/Poisson/Normal and the chi-square interval (class methods)."""
    income, duration, covid = r["income_z_test"], r["duration_z_test"], r["covid_z_test"]
    losers, normal, interval = r["job_losers"], r["job_losers_normal"], r["clt_sigma_interval"]
    streaks = r["streak_z_tests"].values()
    return {
        "RZIncome": num(income["z"], 2),
        "RZIncomeP": num(income["p_value"], 2),
        "RZCritTwo": num(income["critical"], 2),
        "RZCritRight": num(covid["critical"], 3),
        "RIncomeCV": pct(r["income_cv"] / 100, 1),
        **{f"RBayes{s}": pct(r["bayes_from_u"][s], 1) for s in STATES},
        "RChiCritical": num(r["chi2_critical"], 2),
        "RChiDof": str(r["chi2_dof"]),
        "RZDuration": num(duration["z"], 2),
        "RZDurationP": num(duration["p_value"], 2),
        "RLosersWorkers": f"{losers['workers']:,}",
        "RLosersAtLeast": str(losers["at_least"]),
        "RLosersMean": num(losers["mean"], 2),
        "RLosersVar": num(losers["variance"], 2),
        "RLosersSd": num(normal["sd"], 2),
        "RLosersBinom": pct(losers["binomial_tail"]),
        "RLosersPoisson": pct(losers["poisson_tail"]),
        "RLosersNormal": pct(normal["probability"]),
        "RLosersZ": num(normal["z"], 2),
        "RCLTSigmaS": num(interval["s"], 4),
        "RCLTSigmaLow": num(interval["low"], 4),
        "RCLTSigmaHigh": num(interval["high"], 4),
        "RCLTSigmaTheory": num(interval["theory"], 4),
        "RCLTSigmaDof": str(interval["dof"]),
        "RStreakZMax": num(max(abs(s["z"]) for s in streaks), 2),
        "RStreakPMin": num(min(s["p_value"] for s in streaks), 2),
        "RCovidZ": num(covid["z"], 0),
        "RCovidN": f"{covid['n']:,}",
    }


def build_numbers(results: dict[str, Any], lang: str = "en") -> dict[str, str]:
    """All named numbers, formatted as plain text. Names are valid LaTeX macro names.

    Only month names depend on the language; every other value is the same in both.
    """
    check_language(lang)
    numbers = {
        **_model_numbers(results, lang),
        **_story_numbers(results, lang),
        **_random_variable_numbers(results, lang),
        **_simulation_numbers(results),
        **_class_method_numbers(results),
    }
    bad = [name for name in numbers if not MACRO_NAME.match(name)]
    if bad:
        raise ValueError(f"Invalid macro names: {bad}")
    return numbers


# ---------------------------------------------------------------------------
# LaTeX output
# ---------------------------------------------------------------------------

def latex_escape(text: str) -> str:
    """Escape the characters our numbers can contain (%, $)."""
    return text.replace("\\", r"\textbackslash{}").replace("%", r"\%").replace("$", r"\$")


def to_latex_macros(numbers: dict[str, str]) -> str:
    """One \\newcommand per number, sorted by name."""
    header = "% Generated by markov_labor.report from outputs/results.json. Do not edit.\n"
    lines = [rf"\newcommand{{\{name}}}{{{latex_escape(value)}\xspace}}"
             for name, value in sorted(numbers.items())]
    return header + "\n".join(lines) + "\n"


def write_latex_macros(numbers: dict[str, str], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(to_latex_macros(numbers))
    return path
