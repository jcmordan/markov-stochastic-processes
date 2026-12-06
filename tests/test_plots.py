"""Smoke tests for markov_labor.plots: every chart builds, has content and saves."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from matplotlib.colors import to_rgb  # noqa: E402

from markov_labor import calculator, exports, markov, plots  # noqa: E402

P = np.array([[0.95, 0.02, 0.03], [0.25, 0.55, 0.20], [0.05, 0.02, 0.93]])
PI = markov.stationary_by_eigenvector(P)
RNG = np.random.default_rng(0)


def _forecast_table() -> pd.DataFrame:
    idx = pd.date_range("2020-02-01", periods=5, freq="MS")
    return pd.DataFrame({"predicted_rate": [0.035, 0.04, 0.045, 0.05, 0.05],
                         "actual_rate": [0.035, 0.044, 0.148, 0.13, 0.11]}, index=idx)


CHARTS = {
    "pmf": lambda: plots.plot_pmf(PI, "PMF"),
    "running": lambda: plots.plot_running_average(RNG.random(500), 0.5, "LLN", "mean"),
    "matrices": lambda: plots.plot_matrices({"A": P, "B": P.T / P.T.sum(1, keepdims=True)}, "P"),
    "path": lambda: plots.plot_distribution_path(markov.distribution_path(PI, P, 24), PI, "path"),
    "starts": lambda: plots.plot_convergence_from_starts(
        {"all E": markov.distribution_path(np.array([1.0, 0, 0]), P, 50),
         "all U": markov.distribution_path(np.array([0, 1.0, 0]), P, 50)}, PI[1], "conv"),
    "decay": lambda: plots.plot_distance_decay(
        markov.distance_to_stationary(np.array([1.0, 0, 0]), P, 50), 0.9, "decay"),
    "forecast": lambda: plots.plot_forecast_vs_actual(_forecast_table(), "covid"),
    "monthly": lambda: plots.plot_monthly_probability(
        pd.date_range("2019-01-01", periods=36, freq="MS"), RNG.random(36) * 0.02,
        {"normal": (pd.Timestamp("2019-01-01"), pd.Timestamp("2019-12-01")),
         "covid": (pd.Timestamp("2020-01-01"), pd.Timestamp("2021-12-01"))}, "E->U", "prob"),
    "periods": lambda: plots.plot_period_comparison(
        {"normal": PI, "covid": PI, "recovery": PI},
        {"normal": "Normal", "covid": "COVID", "recovery": "Recovery"}, "pi"),
    "sensitivity": lambda: plots.plot_sensitivity(
        markov.sensitivity_table(P, "E", "U", [0.8, 1.0, 1.2]), "sens"),
    "jensen": lambda: plots.plot_jensen(np.arange(1, 7), np.arange(1, 7) * 900.0,
                                        np.arange(1, 7) * 1000.0, "jensen"),
    "durations": lambda: plots.plot_duration_models(
        np.arange(1, 10), 0.45 * 0.55 ** np.arange(9), np.linspace(0, 9, 50),
        0.6 * np.exp(-0.6 * np.linspace(0, 9, 50)), RNG.geometric(0.45, 1000), "T"),
    "cdfs": lambda: plots.plot_cdfs({"step": (np.arange(5), np.linspace(0, 1, 5), "steps-post")},
                                    "cdf", "x"),
    "clt": lambda: plots.plot_clt({5: RNG.random(300), 50: RNG.random(300)}, 0.5, "clt"),
    "mc": lambda: plots.plot_mc_error(pd.DataFrame({"n": [10, 100], "rmse": [0.1, 0.03],
                                                    "theory_se": [0.1, 0.0316]}), "mc"),
    "streaks": lambda: plots.plot_streaks([1, 2, 3], [0.55, 0.54, 0.56], 0.55, "streaks"),
}


@pytest.mark.parametrize("name", sorted(CHARTS))
def test_chart_builds_with_content_and_saves(name: str, tmp_path: Path):
    fig = CHARTS[name]()
    try:
        assert fig.axes, "chart has no axes"
        assert fig.axes[0].has_data()
        pdf, png = exports.save_figure(fig, f"chart_{name}", tmp_path)
        assert pdf.stat().st_size > 0 and png.stat().st_size > 0
    finally:
        plt.close(fig)


def _legend_texts(fig) -> list[str]:
    return [t.get_text() for t in fig.axes[0].get_legend().get_texts()]


def test_discrete_calculator_chart_highlights_the_region_and_names_it():
    result = calculator.calculate("binomial", "between", n=10, p=0.5, a=2, b=4)
    fig = plots.plot_calculator(result)
    try:
        ax = fig.axes[0]
        highlighted = [p for p in ax.patches if p.get_facecolor()[:3] == to_rgb(plots.STATE_COLORS["E"])]
        assert len(highlighted) == 3  # k = 2, 3, 4
        assert any("P(2 ≤ X ≤ 4)" in text for text in _legend_texts(fig))
        assert result.event in ax.get_title()
    finally:
        plt.close(fig)


def test_discrete_calculator_chart_open_ended_region_reaches_the_last_bar():
    result = calculator.calculate("poisson", "at_least", rate=3.0, k=6)
    fig = plots.plot_calculator(result)
    try:
        highlighted = [p for p in fig.axes[0].patches
                       if p.get_facecolor()[:3] == to_rgb(plots.STATE_COLORS["E"])]
        assert len(highlighted) == len([x for x in result.chart_x if x >= 6])
    finally:
        plt.close(fig)


def test_continuous_calculator_chart_shades_the_region_and_names_it():
    result = calculator.calculate("exponential", "between", rate=0.5, a=1.0, b=3.0)
    fig = plots.plot_calculator(result)
    try:
        ax = fig.axes[0]
        assert ax.has_data() and len(ax.collections) == 1  # the shaded area
        assert any("P(1 ≤ T ≤ 3)" in text for text in _legend_texts(fig))
    finally:
        plt.close(fig)


def test_continuous_calculator_chart_for_the_normal_approximation_and_a_single_point():
    for result in (calculator.calculate("normal", "at_most", n=100, p=0.5, k=40),
                   calculator.calculate("exponential", "equal", rate=1.0, k=2.0)):
        fig = plots.plot_calculator(result)
        try:
            assert fig.axes[0].has_data()
            assert any(result.event in text for text in _legend_texts(fig))
        finally:
            plt.close(fig)


@pytest.mark.parametrize("kwargs", [
    {"distribution": "binomial", "query": "at_least", "n": 1000, "p": 0.0141, "k": 20},
    {"distribution": "exponential", "query": "between", "rate": 0.5, "a": 1.0, "b": 3.0},
])
def test_calculator_chart_text_can_be_replaced_with_plain_words(kwargs):
    result = calculator.calculate(**kwargs)
    fig = plots.plot_calculator(result, title="Plain title", xlabel="Plain x", ylabel="Plain y",
                                region_label="Plain region")
    try:
        ax = fig.axes[0]
        assert ax.get_title() == "Plain title"
        assert ax.get_xlabel() == "Plain x"
        assert ax.get_ylabel() == "Plain y"
        assert "Plain region" in _legend_texts(fig)
        assert not any(result.event in text for text in _legend_texts(fig))
    finally:
        plt.close(fig)


def test_calculator_chart_defaults_are_unchanged_without_overrides():
    result = calculator.calculate("binomial", "at_least", n=1000, p=0.0141, k=20)
    fig = plots.plot_calculator(result)
    try:
        ax = fig.axes[0]
        assert ax.get_xlabel() == "Value"
        assert ax.get_ylabel() == "Probability  P(X = k)"
        assert ax.get_title() == f"{result.title}: {result.event} = {result.probability:.4g}"
        assert f"{result.event} = {result.probability:.4g}" in _legend_texts(fig)
    finally:
        plt.close(fig)


def _highlighted(fig) -> list:
    return [p for p in fig.axes[0].patches if p.get_facecolor()[:3] == to_rgb(plots.STATE_COLORS["E"])]


@pytest.mark.parametrize("kwargs", [
    {"distribution": "binomial", "query": "equal", "n": 100_000, "p": 0.5, "k": 100_000},
    {"distribution": "geometric", "query": "at_least", "p": 0.5, "k": 10 ** 9},
])
def test_thinned_discrete_chart_still_highlights_the_region(kwargs):
    result = calculator.calculate(**kwargs)
    fig = plots.plot_calculator(result)
    try:
        assert len(_highlighted(fig)) >= 1
    finally:
        plt.close(fig)


def test_chart_for_a_region_outside_the_support_builds_with_nothing_highlighted():
    result = calculator.calculate("binomial", "at_least", n=10, p=0.5, k=11)
    fig = plots.plot_calculator(result)
    try:
        assert result.probability == 0.0
        assert _highlighted(fig) == []
        assert any(result.event in text for text in _legend_texts(fig))
    finally:
        plt.close(fig)


def test_pmf_chart_defaults_are_unchanged_without_overrides():
    fig = plots.plot_pmf(PI, "PMF")
    try:
        ax = fig.axes[0]
        assert ax.get_ylabel() == "Probability"
        assert [t.get_text() for t in ax.get_xticklabels()] == [
            f"{s}\n{plots.STATE_NAMES[s]}" for s in plots.STATES]
        assert [t.get_text() for t in ax.texts] == [f"{p:.1%}" for p in PI]
    finally:
        plt.close(fig)


def test_pmf_chart_overrides_set_y_label_ticks_and_bar_labels():
    fig = plots.plot_pmf(PI, "PMF", ylabel="Chance", tick_labels=["Employed", "Unemployed", "Not in the labor force"],
                         bar_labels=["a", "b", "c"])
    try:
        ax = fig.axes[0]
        assert ax.get_ylabel() == "Chance"
        assert [t.get_text() for t in ax.get_xticklabels()] == ["Employed", "Unemployed", "Not in the labor force"]
        assert [t.get_text() for t in ax.texts] == ["a", "b", "c"]
        assert [p.get_height() for p in ax.patches] == pytest.approx(list(PI))
        assert [p.get_facecolor()[:3] for p in ax.patches] == [to_rgb(plots.STATE_COLORS[s]) for s in plots.STATES]
    finally:
        plt.close(fig)


def test_pmf_chart_keeps_its_square_size_and_decimal_axis_by_default():
    fig = plots.plot_pmf(PI, "PMF")
    try:
        assert tuple(fig.get_size_inches()) == pytest.approx(plots.SQUARE)
        assert "%" not in fig.axes[0].yaxis.get_major_formatter()(0.5, 0)
    finally:
        plt.close(fig)


def test_pmf_chart_can_be_wide_with_a_percent_axis():
    fig = plots.plot_pmf(PI, "PMF", size=plots.WIDE, percent_axis=True)
    try:
        assert tuple(fig.get_size_inches()) == pytest.approx(plots.WIDE)
        assert fig.axes[0].yaxis.get_major_formatter()(0.5, 0) == "50%"
    finally:
        plt.close(fig)


def test_state_and_period_colors_are_distinct():
    colors = list(plots.STATE_COLORS.values()) + list(plots.PERIOD_COLORS.values())
    assert len(set(colors)) == len(colors)
