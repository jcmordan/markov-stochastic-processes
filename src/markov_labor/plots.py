"""All charts, in one consistent style (matplotlib).

Rules (checked with a colorblind validator):
- States always use the same colors: E blue, U orange, N aqua.
- Periods always use the same colors + hatching: Normal violet, COVID red, Recovery green.
- Lines and bars carry direct labels, so color is never the only clue.
- One y-axis per chart. Thin lines, light grid.

Every function returns a matplotlib Figure. Save it with exports.save_figure().
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from scipy import stats

from markov_labor import STATE_NAMES, STATES

if TYPE_CHECKING:
    from markov_labor.calculator import CalculatorResult

# ---------------------------------------------------------------------------
# Style constants
# ---------------------------------------------------------------------------

STATE_COLORS: dict[str, str] = {"E": "#257de0", "U": "#f47230", "N": "#00b894"}
PERIOD_COLORS: dict[str, str] = {"normal": "#6a4ce2", "covid": "#ec4647", "recovery": "#008a17"}
PERIOD_HATCHES: dict[str, str] = {"normal": "", "covid": "//", "recovery": ".."}
PERIOD_SHORT_NAMES: dict[str, str] = {"normal": "Normal", "covid": "COVID", "recovery": "Recovery"}
SHADE_ALPHA = 0.08
LABEL_ROWS = (0.98, 0.90)  # alternate label heights (axes fraction) so labels never collide
INK, INK_SECONDARY = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
REFERENCE = "#191919"  # dashed reference lines (theory, pi)
HEATMAP_CMAP = "Blues"
WIDE: tuple[float, float] = (7.0, 3.6)
SQUARE: tuple[float, float] = (4.2, 3.6)
LINE_WIDTH = 2.0
BAR_WIDTH = 0.26

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.edgecolor": AXIS, "axes.labelcolor": INK_SECONDARY,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.axisbelow": True,  # grid lines behind bars and lines
    "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": INK_SECONDARY,
    "ytick.color": INK_SECONDARY, "legend.frameon": False, "text.color": INK,
    "pdf.fonttype": 42,  # real text in PDFs (selectable, editable)
})


def _new(size: tuple[float, float] = WIDE, ncols: int = 1) -> tuple[Figure, np.ndarray]:
    fig, axes = plt.subplots(1, ncols, figsize=size, layout="constrained", squeeze=False)
    return fig, axes[0]


def _label_line_end(ax: Axes, x: float, y: float, text: str, color: str) -> None:
    ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points",
                va="center", fontsize=9, color=INK, fontweight="bold",
                bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": color, "lw": 1})


def _percent_axis(ax: Axes, decimals: int = 0) -> None:
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.{decimals}%}"))


# ---------------------------------------------------------------------------
# Topics 2, 3b, 4: distributions of X
# ---------------------------------------------------------------------------

def plot_pmf(probabilities: Sequence[float], title: str, *, ylabel: str = "Probability",
             tick_labels: Sequence[str] | None = None, bar_labels: Sequence[str] | None = None,
             size: tuple[float, float] = SQUARE, percent_axis: bool = False) -> Figure:
    """Topic 2: bar chart of P(X = E), P(X = U), P(X = N), each bar labeled.

    The keyword-only options replace the y label, the x tick texts (default "E\\nEmployed") and the
    bar texts (default one-decimal percents), for pages that avoid notation. `size` sets the figure
    size (a wide size fits a full-width web page) and `percent_axis` shows the y axis in percent.
    """
    ticks = tick_labels if tick_labels is not None else [f"{s}\n{STATE_NAMES[s]}" for s in STATES]
    texts = bar_labels if bar_labels is not None else [f"{p:.1%}" for p in probabilities]
    fig, (ax,) = _new(size)
    if percent_axis:
        _percent_axis(ax)
    bars = ax.bar(STATES, probabilities, color=[STATE_COLORS[s] for s in STATES], width=0.6)
    ax.bar_label(bars, labels=list(texts), padding=2)
    ax.set_xticks(range(len(STATES)), list(ticks), fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="x", visible=False)
    return fig


def plot_running_average(values: np.ndarray, target: float, title: str, ylabel: str,
                         target_label: str = "Expected value") -> Figure:
    """Topics 3b and 12: running sample mean getting closer to the expected value."""
    running = np.cumsum(values) / np.arange(1, len(values) + 1)
    fig, (ax,) = _new()
    n = np.arange(1, len(values) + 1)
    ax.plot(n, running, color=STATE_COLORS["E"], lw=LINE_WIDTH, label="Sample mean")
    ax.axhline(target, color=REFERENCE, ls="--", lw=1.2, label=f"{target_label} = {target:,.4g}")
    ax.set_xscale("log")
    ax.set_xlabel("Number of observations n (log scale)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="best")
    return fig


# ---------------------------------------------------------------------------
# Topics 5, 6, 18: matrices as heatmaps
# ---------------------------------------------------------------------------

def _heatmap(ax: Axes, matrix: np.ndarray, title: str, fmt: str, vmax: float | None) -> None:
    ax.imshow(matrix, cmap=HEATMAP_CMAP, vmin=0, vmax=vmax or matrix.max())
    limit = (vmax or matrix.max()) * 0.6
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, format(value, fmt), ha="center", va="center", fontsize=9,
                color="white" if value > limit else INK)
    ax.set_xticks(range(len(STATES)), STATES)
    ax.set_yticks(range(len(STATES)), STATES)
    ax.set_xlabel("Next month")
    ax.set_ylabel("This month")
    ax.set_title(title, fontsize=10)
    ax.grid(False)


def plot_matrices(matrices: Mapping[str, np.ndarray], title: str, fmt: str = ".3f",
                  shared_scale: bool = True) -> Figure:
    """Topics 5, 6, 18: one heatmap per matrix, side by side, values written in each cell."""
    fig, axes = _new((3.3 * len(matrices), 3.4), ncols=len(matrices))
    vmax = max(float(m.max()) for m in matrices.values()) if shared_scale else None
    for ax, (name, matrix) in zip(axes, matrices.items()):
        _heatmap(ax, np.asarray(matrix), name, fmt, vmax)
    fig.suptitle(title, fontweight="bold")
    return fig


# ---------------------------------------------------------------------------
# Topics 19-20: state distribution over time
# ---------------------------------------------------------------------------

def plot_distribution_path(path: np.ndarray, stationary: np.ndarray, title: str) -> Figure:
    """Topic 19: shares of E, U and N over t months, with the stationary values dashed."""
    fig, (ax,) = _new()
    t = np.arange(path.shape[0])
    for k, s in enumerate(STATES):
        ax.plot(t, path[:, k], color=STATE_COLORS[s], lw=LINE_WIDTH)
        ax.axhline(stationary[k], color=STATE_COLORS[s], ls="--", lw=1)
        _label_line_end(ax, t[-1], path[-1, k], f"{s} {path[-1, k]:.1%}", STATE_COLORS[s])
    ax.set_xlabel("Months t")
    ax.set_ylabel("Share of adults")
    _percent_axis(ax)
    ax.set_title(title)
    return fig


def plot_convergence_from_starts(paths: Mapping[str, np.ndarray], stationary_u: float,
                                 title: str) -> Figure:
    """Topic 20: share unemployed over time from different starts -> same long-run value."""
    fig, (ax,) = _new()
    styles = ["-", "--", ":", "-."]
    u = STATES.index("U")
    for style, (name, path) in zip(styles, paths.items()):
        ax.plot(path[:, u], ls=style, lw=LINE_WIDTH, color=STATE_COLORS["U"], label=name)
    ax.axhline(stationary_u, color=REFERENCE, lw=1, label=f"Stationary π_U = {stationary_u:.2%}")
    _percent_axis(ax)
    ax.set_xlabel("Months t")
    ax.set_ylabel("Share unemployed π_U(t)")
    ax.set_title(title)
    ax.legend(loc="upper right")
    return fig


def plot_distance_decay(distance: np.ndarray, lambda2: float, title: str) -> Figure:
    """Topic 20: distance to pi on a log scale; it falls like |lambda_2|^t."""
    fig, (ax,) = _new()
    t = np.arange(len(distance))
    ax.semilogy(t, distance, color=STATE_COLORS["E"], lw=LINE_WIDTH, label="Distance to π")
    ax.semilogy(t, distance[0] * lambda2 ** t, color=REFERENCE, ls="--", lw=1.2,
                label=f"|λ₂|^t with |λ₂| = {lambda2:.3f}")
    ax.set_xlabel("Months t")
    ax.set_ylabel("Total variation distance (log scale)")
    ax.set_title(title)
    ax.legend()
    return fig


def plot_forecast_vs_actual(table: pd.DataFrame, title: str) -> Figure:
    """Topic 19: forecast with the old rules vs the real unemployment rate."""
    fig, (ax,) = _new()
    ax.plot(table.index, table["actual_rate"], color=PERIOD_COLORS["covid"], lw=LINE_WIDTH,
            marker="o", ms=4, label="Real (BLS)")
    ax.plot(table.index, table["predicted_rate"], color=PERIOD_COLORS["normal"], lw=LINE_WIDTH,
            ls="--", label="Markov forecast with P_normal")
    peak = table["actual_rate"].idxmax()
    ax.annotate(f"Real peak {table.loc[peak, 'actual_rate']:.1%}\n"
                f"forecast {table.loc[peak, 'predicted_rate']:.1%}",
                (peak, table.loc[peak, "actual_rate"]), xytext=(25, -10),
                textcoords="offset points", fontsize=9, arrowprops={"arrowstyle": "-", "color": AXIS})
    _percent_axis(ax)
    ax.set_ylabel("Unemployment rate")
    ax.set_title(title)
    ax.legend(loc="upper right")
    return fig


def plot_monthly_probability(months: pd.DatetimeIndex, values: np.ndarray,
                             periods: Mapping[str, tuple[pd.Timestamp, pd.Timestamp]],
                             title: str, ylabel: str) -> Figure:
    """Time-homogeneity check: one monthly probability (e.g. E -> U) with periods shaded."""
    fig, (ax,) = _new()
    for k, (key, (start, end)) in enumerate(periods.items()):
        ax.axvspan(start, end, color=PERIOD_COLORS[key], alpha=SHADE_ALPHA, lw=0,
                   hatch=PERIOD_HATCHES[key])
        ax.text(start, LABEL_ROWS[k % len(LABEL_ROWS)], f" {PERIOD_SHORT_NAMES[key]}",
                transform=ax.get_xaxis_transform(), va="top", fontsize=8,
                color=PERIOD_COLORS[key], fontweight="bold")
    ax.plot(months, values, color=INK, lw=1.2)
    _percent_axis(ax, 1)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    return fig


def plot_period_comparison(values: Mapping[str, Sequence[float]], labels: Mapping[str, str],
                           title: str) -> Figure:
    """Compare a distribution (E, U, N) across periods: grouped bars, hatched, labeled."""
    fig, (ax,) = _new()
    x = np.arange(len(STATES))
    for k, (key, vec) in enumerate(values.items()):
        bars = ax.bar(x + (k - 1) * BAR_WIDTH, vec, BAR_WIDTH, color=PERIOD_COLORS[key],
                      hatch=PERIOD_HATCHES[key], edgecolor="white", label=labels[key])
        ax.bar_label(bars, labels=[f"{v:.1%}" for v in vec], fontsize=7, padding=1)
    ax.set_xticks(x, [STATE_NAMES[s] for s in STATES])
    _percent_axis(ax)
    ax.set_ylabel("Long-run share π")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="x", visible=False)
    return fig


def plot_sensitivity(table: pd.DataFrame, title: str) -> Figure:
    """Sensitivity: long-run unemployment rate when one probability changes by a factor."""
    fig, (ax,) = _new(SQUARE)
    change = (table["factor"] - 1.0) * 100
    ax.plot(change, table["unemployment_rate"], color=STATE_COLORS["U"], lw=LINE_WIDTH, marker="o")
    for x, y in zip(change, table["unemployment_rate"]):
        ax.annotate(f"{y:.2%}", (x, y), xytext=(0, 6), textcoords="offset points",
                    ha="center", fontsize=8)
    ax.set_xlabel("Change in P(E → U) (%)")
    ax.set_ylabel("Long-run unemployment rate")
    _percent_axis(ax, 1)
    ax.set_title(title)
    return fig


# ---------------------------------------------------------------------------
# Topics 7-10: g(X), Geometric, Exponential, CDF
# ---------------------------------------------------------------------------

def plot_jensen(caps: np.ndarray, e_of_g: np.ndarray, g_of_e: np.ndarray, title: str) -> Figure:
    """Topic 7: E[g(T)] vs g(E[T]) for different benefit caps."""
    fig, (ax,) = _new(SQUARE)
    ax.plot(caps, g_of_e, color=PERIOD_COLORS["normal"], lw=LINE_WIDTH, ls="--", label="g(E[T])")
    ax.plot(caps, e_of_g, color=STATE_COLORS["U"], lw=LINE_WIDTH, marker="o", ms=4, label="E[g(T)]")
    ax.set_xlabel("Benefit cap (months)")
    ax.set_ylabel("Total benefit (USD)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.set_title(title)
    ax.legend()
    return fig


def plot_duration_models(k: np.ndarray, geometric_pmf: np.ndarray, x: np.ndarray,
                         exponential_pdf: np.ndarray, simulated: np.ndarray | None,
                         title: str) -> Figure:
    """Topics 8-9: Geometric PMF (bars), Exponential PDF (line), simulated durations (dots)."""
    fig, (ax,) = _new()
    ax.bar(k, geometric_pmf, color=STATE_COLORS["U"], width=0.7, label="Geometric P(T = k)")
    ax.plot(x, exponential_pdf, color=REFERENCE, lw=LINE_WIDTH, label="Exponential density f(x)")
    if simulated is not None:
        share = np.bincount(simulated, minlength=k.max() + 1)[k] / simulated.size
        ax.plot(k, share, "o", color=STATE_COLORS["E"], ms=5, label="Simulated share")
    ax.set_xlabel("Months unemployed")
    ax.set_ylabel("Probability / density")
    ax.set_title(title)
    ax.legend()
    return fig


def plot_cdfs(curves: Mapping[str, tuple[np.ndarray, np.ndarray, str]], title: str,
              xlabel: str) -> Figure:
    """Topic 10: several CDFs on one chart. curves: name -> (x, F(x), drawstyle)."""
    fig, (ax,) = _new()
    colors = [STATE_COLORS["U"], REFERENCE, STATE_COLORS["E"], STATE_COLORS["N"]]
    styles = ["-", "--", ":", "-."]
    for color, style, (name, (x, y, draw)) in zip(colors, styles, curves.items()):
        ax.plot(x, y, color=color, ls=style, lw=LINE_WIDTH, drawstyle=draw, label=name)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("F(x) = P(X ≤ x)")
    ax.set_title(title)
    ax.legend(loc="lower right")
    return fig


def _calculator_bars(ax: Axes, x: np.ndarray, y: np.ndarray, inside: np.ndarray, label: str) -> None:
    width = float(np.median(np.diff(x))) if len(x) > 1 else 1.0  # > 1 when a long range was thinned
    ax.bar(x[~inside], y[~inside], width=0.9 * width, color=STATE_COLORS["U"], label="Other values")
    ax.bar(x[inside], y[inside], width=0.9 * width, color=STATE_COLORS["E"], label=label)
    ax.set_ylabel("Probability  P(X = k)" if width <= 1 else f"P(X = k), one bar every {width:g} values")


def _calculator_curve(ax: Axes, x: np.ndarray, y: np.ndarray, inside: np.ndarray,
                      result: CalculatorResult, label: str) -> None:
    ax.plot(x, y, color=REFERENCE, lw=LINE_WIDTH, label="Density")
    ax.fill_between(x, y, where=inside, interpolate=True, color=STATE_COLORS["E"], alpha=0.55, label=label)
    if result.region_low == result.region_high:  # one point: an area of width 0, so mark the line
        ax.axvline(result.region_low, color=STATE_COLORS["E"], lw=LINE_WIDTH)
    ax.set_ylabel("Density")


def plot_calculator(result: CalculatorResult, *, title: str | None = None, xlabel: str | None = None,
                    ylabel: str | None = None, region_label: str | None = None) -> Figure:
    """Probability calculator: PMF bars (discrete) or density curve (continuous), region highlighted.

    The region is drawn in a second color AND named in the legend and the title, so color is
    never the only clue. `result` is a calculator.CalculatorResult.
    The keyword-only overrides replace the default texts (the web app uses plain words);
    left as None, the texts stay as the notebook panel shows them.
    """
    x, y = np.asarray(result.chart_x), np.asarray(result.chart_y)
    inside = (x >= result.region_low) & (x <= result.region_high)
    label = f"{result.event} = {result.probability:.4g}"
    fig, (ax,) = _new()
    if result.kind == "discrete":
        _calculator_bars(ax, x, y, inside, region_label or label)
    else:
        _calculator_curve(ax, x, y, inside, result, region_label or label)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel if xlabel is not None else "Value")
    ax.set_title(title if title is not None else f"{result.title}: {label}")
    ax.legend(loc="upper right")
    return fig


# ---------------------------------------------------------------------------
# Topics 11-13 and Monte Carlo
# ---------------------------------------------------------------------------

def plot_clt(means_by_n: Mapping[int, np.ndarray], mu: float, title: str) -> Figure:
    """Topic 11: histograms of sample means for growing n, each with its Normal curve."""
    fig, axes = _new((3.0 * len(means_by_n), 3.2), ncols=len(means_by_n))
    for ax, (n, means) in zip(axes, means_by_n.items()):
        ax.hist(means, bins=30, density=True, color=STATE_COLORS["U"], edgecolor="white", lw=0.5)
        grid = np.linspace(means.min(), means.max(), 200)
        ax.plot(grid, stats.norm.pdf(grid, means.mean(), means.std()), color=REFERENCE, lw=1.5)
        ax.axvline(mu, color=PERIOD_COLORS["normal"], ls="--", lw=1)
        ax.set_title(f"n = {n} people", fontsize=10)
        ax.set_xlabel("Sample mean")
        ax.set_yticks([])
        ax.text(0.98, 0.97, f"skew = {stats.skew(means):.2f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=8, color=INK_SECONDARY)
    fig.suptitle(title, fontweight="bold")
    return fig


def plot_mc_error(table: pd.DataFrame, title: str) -> Figure:
    """Monte Carlo: error vs number of simulated people, log-log, with the 1/sqrt(n) line."""
    fig, (ax,) = _new(SQUARE)
    ax.loglog(table["n"], table["rmse"], "o-", color=STATE_COLORS["E"], lw=LINE_WIDTH,
              label="Measured error (RMSE)")
    ax.loglog(table["n"], table["theory_se"], "--", color=REFERENCE, lw=1.2,
              label="Theory  √(p(1−p)/n)")
    ax.set_xlabel("Simulated people n (log)")
    ax.set_ylabel("Error (log)")
    ax.set_title(title)
    ax.legend()
    return fig


def plot_streaks(streaks: Sequence[int], shares: Sequence[float], p_stay: float,
                 title: str) -> Figure:
    """Topic 12: chance of staying unemployed after a streak; flat = no 'compensation'."""
    fig, (ax,) = _new(SQUARE)
    bars = ax.bar([str(s) for s in streaks], shares, color=STATE_COLORS["U"], width=0.6)
    ax.bar_label(bars, labels=[f"{v:.1%}" for v in shares], padding=2, fontsize=8)
    ax.axhline(p_stay, color=REFERENCE, ls="--", lw=1.2, label=f"P(U → U) = {p_stay:.1%}")
    ax.set_xlabel("Months already unemployed in a row")
    ax.set_ylabel("Share still unemployed next month")
    _percent_axis(ax)
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(axis="x", visible=False)
    return fig
