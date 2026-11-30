"""Notebook cells, part 1: cover, setup, data, Part I and Part II (Topics 1-10)."""

COVER = r"""
<div align="center" style="text-align:center; font-family:Georgia, 'Times New Roman', serif; line-height:1.5;">

<p style="font-size:17px; letter-spacing:1px;"><b>UNIVERSIDAD AUTÓNOMA DE SANTO DOMINGO</b><br>
<span style="font-size:14px;">Faculty of Sciences – School of Computer Science<br>
Master's in Data Science and Artificial Intelligence</span></p>

<br>
<p style="font-size:17px;">Introduction to Probability Distributions for Data Science and AI — EST-8515</p>

<p style="font-size:34px; color:#2e3a8c;"><b>Final Project 1</b></p>
<p style="font-size:21px;">Markov Chains on the US Job Market</p>
<p style="font-size:14px;">Random variables, linear algebra and Markov processes applied to labor force flows (BLS, 1990–2026)</p>

<br>
<table align="center" style="margin:auto; border:none; font-size:14px;">
<tr><td align="right"><b>Group:</b></td><td align="left">Neural Minds (#5)</td></tr>
<tr><td align="right"><b>Teacher:</b></td><td align="left">Ing. Rubén Darío Estrella</td></tr>
</table>

<br>
<table align="center" style="margin:auto; border-collapse:collapse; border-top:2px solid #222; border-bottom:2px solid #222; font-size:14px;">
<tr style="border-bottom:1px solid #222;"><th align="left" style="padding:4px 14px;">Member</th><th style="padding:4px 14px;">Student ID</th></tr>
<tr><td style="padding:3px 14px;">Jhonatan Inoa Otero</td><td align="center">100801326</td></tr>
<tr><td style="padding:3px 14px;">Juan Carlos Mordan</td><td align="center">CF5810</td></tr>
<tr><td style="padding:3px 14px;">Rafael Guitian Terrero</td><td align="center">100834627</td></tr>
<tr><td style="padding:3px 14px;">Marvin de la Cruz</td><td align="center">100839170</td></tr>
<tr><td style="padding:3px 14px;">Jesus Adalberto Rivera Martínez</td><td align="center">100834304</td></tr>
</table>

<br><br>
<p style="font-size:14px;">Santo Domingo, D. N. — December 2026</p>
</div>
"""

TOC = r"""
## How to use this notebook

1. Click **Runtime → Run all** (Colab) or **Run All** (Jupyter). Nothing else is needed.
2. The first cell downloads the project from GitHub (only in Colab).
3. Every chart is saved to `outputs/figures/` (PDF + PNG), every table to `outputs/tables/`,
   and every key number to `outputs/results.json`. The paper and the slides are built from these files.

**The story:** we **learn** the rules of the US job market from normal years, we see COVID
**break** them, and we see the market **recover**.

## Contents
★ = shown in the live demo.

0. [Setup](#setup) · [The data ★](#data)
1. **Part I – Random variables:** [Topic 1](#t1) · [Topic 2 ★](#t2) · [Topic 3a ★](#t3a) · [Topic 3b](#t3b) · [Topic 4](#t4)
2. **Part II – Multivariate, transformations and types:** [Topic 5](#t5) · [Topic 6](#t6) · [Topic 7 ★](#t7) · [Topic 8](#t8) · [Topic 9](#t9) · [Topic 10](#t10)
3. **Part III – Asymptotics and randomness:** [Topic 13](#t13) · [Topic 12 ★](#t12) · [Topic 11 ★](#t11) · [Monte Carlo error](#mc)
4. **Part IV – Linear algebra:** [Topic 14](#t14) · [Topic 15](#t15) · [Topic 16](#t16) · [Topic 17](#t17)
5. **Part V – Markov chains (learn → break → recover):** [Topic 18 ★](#t18) · [Topic 19 ★](#t19) · [Topic 20 ★](#t20) · [Rules over time](#homog) · [Sensitivity](#sens)
6. [Reproducible checks](#checks) · [Summary ★](#summary) · [References](#refs)

Words you do not know? See the [glossary](https://github.com/jcmordan/markov-stochastic-processes/blob/main/docs/glossary.md).
"""

SETUP_MD = r"""
<a id="setup"></a>
## 0. Setup
In Colab, this cell downloads the project and adds its code (`src/`) to Python. Locally, it finds the project folder.
"""

SETUP_CODE = r"""
# Setup: works in Google Colab and locally.
import os
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/jcmordan/markov-stochastic-processes.git"
COLAB_FOLDER = Path("/content/markov-stochastic-processes")
IN_COLAB = "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ


def find_project_root() -> Path | None:
    # Look in this folder and its parents for src/markov_labor.
    for folder in [Path.cwd(), *Path.cwd().parents]:
        if (folder / "src" / "markov_labor").is_dir():
            return folder
    return None


ROOT = find_project_root()
if ROOT is None and IN_COLAB:
    if not COLAB_FOLDER.exists():
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(COLAB_FOLDER)], check=True)
    ROOT = COLAB_FOLDER
if ROOT is None:
    raise FileNotFoundError("Project folder not found. Open demo.ipynb from the project folder.")

os.chdir(ROOT)
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
print(f"Project folder: {ROOT}  |  Running in Colab: {IN_COLAB}")
"""

IMPORTS_CODE = r"""
# Libraries (all are already installed in Colab) and our own package markov_labor.
import time

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

from markov_labor import SEED, STATE_NAMES, STATES
from markov_labor import data, exports, linalg, markov, plots
from markov_labor import random_vars as rv
from markov_labor import simulation as sim

%matplotlib inline
pd.set_option("display.precision", 4)
E, U, N = (STATES.index(s) for s in STATES)
WIDE = {"description_width": "initial"}


def show(fig) -> None:
    # Show a chart once (and free its memory).
    display(fig)
    plt.close(fig)


def save(fig, name: str) -> None:
    # Save a chart for the paper and the slides (PDF + PNG) without showing it.
    exports.save_figure(fig, name)
    plt.close(fig)


def show_and_save(fig, name: str) -> None:
    exports.save_figure(fig, name)
    show(fig)


def record(**values) -> None:
    # Save key numbers to outputs/results.json.
    exports.update_results(values)


print(f"Seed = {SEED}. States = {STATES}.")
"""

DATA_MD = r"""
<a id="data"></a>
## The data ★
**Source:** US Bureau of Labor Statistics (BLS), Current Population Survey, published on FRED.
Each month, BLS counts how many people moved between **E**mployed, **U**nemployed and **N**ot in the labor force.
Full explanation: [docs/data.md](https://github.com/jcmordan/markov-stochastic-processes/blob/main/docs/data.md).

We load a saved copy (snapshot) so the demo works without internet. Set `REFRESH_FROM_FRED = True` to download the newest data.
"""

DATA_CODE = r"""
REFRESH_FROM_FRED = False  # True = download the newest data from FRED (needs internet)

df = data.refresh_snapshot() if REFRESH_FROM_FRED else data.load_snapshot()
print(f"{len(df)} months, {df.index[0]:%b %Y} to {df.index[-1]:%b %Y}, {df.shape[1]} series (thousands of people).")

months, flows = data.monthly_flows(df)
last_flows = pd.DataFrame(flows[-1], index=[f"from {s}" for s in STATES], columns=[f"to {s}" for s in STATES])
display(Markdown(f"**Flows in {months[-1]:%B %Y}** (thousands of people):"))
display(last_flows.astype(int))
"""

MODELS_CODE = r"""
# Fit one Markov chain per period (we explain this in Part V). We use these results everywhere.
MODELS = {key: markov.fit_period(df, period) for key, period in data.PERIODS.items()}
P_NORMAL = MODELS["normal"].P
PI_NORMAL = MODELS["normal"].stationary
SHARES = data.stock_distribution(df)  # real share of E, U, N each month
LATEST = SHARES.index[-1]
PI_REAL = SHARES.loc[LATEST].to_numpy()

periods_table = pd.DataFrame([{
    "period": m.period.label, "first month": f"{m.flows.first_month:%Y-%m}",
    "last month": f"{m.flows.last_month:%Y-%m}", "months used": m.flows.months_used,
    "empty months skipped": m.flows.months_skipped} for m in MODELS.values()])
display(periods_table)
exports.save_table(periods_table, "tab_periods")

gap = data.flow_stock_gap(df).median()
print("Flows vs stocks: median gap", ", ".join(f"{s} {gap[s]:+.2%}" for s in STATES),
      "-> very small, so the flows are a good base for probabilities.")
record(data_first_month=df.index[0], data_last_month=df.index[-1], months_skipped_total=int(len(df) - len(months)),
       flow_stock_median_gap=gap.to_dict(), periods=periods_table.to_dict("records"))
"""

PART1_MD = r"""
# Part I – Random variables
"""

T1_MD = r"""
<a id="t1"></a>
## [Topic 1] Random variable
Pick a random adult. **X_t = their labor state in month t.** The sample space is {E, U, N}.
X_t is a *random variable*: before we look, we do not know its value. Below: 5 simulated people for 12 months.
"""

T1_CODE = r"""
paths = sim.simulate_paths(P_NORMAL, PI_REAL, n_people=5, months=12, rng=sim.make_rng(SEED))
pd.DataFrame([[STATES[s] for s in row] for row in paths],
             index=[f"Person {i + 1}" for i in range(len(paths))],
             columns=[f"t={t}" for t in range(paths.shape[1])])
"""

T2_MD = r"""
<a id="t2"></a>
## [Topic 2] Probability distribution (PMF) of a finite random variable ★
The PMF gives P(X = E), P(X = U), P(X = N). From real data: share of adults in each state. **Move the slider** to pick a month.
"""

T2_CODE = r"""
save(plots.plot_pmf(PI_REAL, f"PMF of X in {LATEST:%B %Y} (real data)"), "fig02_pmf_latest")
record(pmf_month=LATEST, pmf_real=dict(zip(STATES, PI_REAL)))


def show_pmf(month: str) -> None:
    p = SHARES.loc[pd.Timestamp(month)].to_numpy()
    display(rv.pmf_table(p).round(4))
    show(plots.plot_pmf(p, f"PMF of X in {pd.Timestamp(month):%B %Y}"))


widgets.interact(show_pmf, month=widgets.SelectionSlider(
    options=[f"{d:%Y-%m}" for d in SHARES.index], value=f"{LATEST:%Y-%m}", description="Month",
    continuous_update=False, layout=widgets.Layout(width="70%")));
"""

T3A_MD = r"""
<a id="t3a"></a>
## [Topic 3a] Expectation and games of chance: is unemployment insurance a fair bet? ★
A worker pays a premium **c** each month. If they lose their job next month (probability **q = P(E→U)**),
they receive the benefits **B** (expected total over the unemployment spell, see Topic 7).

- Worker's expected gain: **E[gain] = q·B − c**.
- **Fair game:** E[gain] = 0, so the fair premium is **c\* = q·B**.
- An insurer charges more than c\*: that extra is its **expected advantage** (like a casino's house edge).
"""

T3A_CODE = r"""
Q_JOB_LOSS = P_NORMAL[E, U]
P_EXIT = rv.exit_probability(P_NORMAL)
PAYOUT = rv.expected_capped_benefit(P_EXIT, rv.DEFAULT_BENEFIT_CAP_MONTHS)
FAIR = rv.fair_premium(Q_JOB_LOSS, PAYOUT)
MARKUPS = [0.0, 0.10, 0.30]
fair_table = pd.DataFrame([{
    "premium (USD/month)": FAIR * (1 + m), "markup": f"{m:.0%}",
    "worker expected gain": rv.expected_gain(Q_JOB_LOSS, PAYOUT, FAIR * (1 + m)),
    "insurer expected advantage": FAIR * m} for m in MARKUPS])
print(f"q = P(E->U) = {Q_JOB_LOSS:.4f}   B = expected benefits = ${PAYOUT:,.0f}   fair premium c* = ${FAIR:,.2f}/month")
display(fair_table.round(2))
exports.save_table(fair_table, "tab03a_fair_premium", digits=2)
record(q_job_loss=Q_JOB_LOSS, expected_payout=PAYOUT, fair_premium=FAIR)


def premium_game(markup_percent: int, cap_months: int) -> None:
    payout = rv.expected_capped_benefit(P_EXIT, cap_months)
    fair = rv.fair_premium(Q_JOB_LOSS, payout)
    premium = fair * (1 + markup_percent / 100)
    gain = rv.expected_gain(Q_JOB_LOSS, payout, premium)
    verdict = "FAIR game" if abs(gain) < 0.005 else ("worker loses on average" if gain < 0 else "worker wins on average")
    print(f"Benefits B = ${payout:,.0f}  fair c* = ${fair:,.2f}  premium = ${premium:,.2f}  "
          f"worker E[gain] = ${gain:,.2f}/month -> {verdict}")


widgets.interact(premium_game,
                 markup_percent=widgets.IntSlider(0, 0, 50, 5, description="Insurer markup (%)", style=WIDE),
                 cap_months=widgets.IntSlider(6, 1, 12, 1, description="Benefit cap (months)", style=WIDE));
"""

T3B_MD = r"""
<a id="t3b"></a>
## [Topic 3b] Mean vs expectation
**Expectation** E[Y] is a number from the model. **Mean** is the average of data we actually see.
Y = monthly income by state (illustrative values: E = \$5,000, U = \$2,000, N = \$0).
We sample n random adults: the sample mean gets close to E[Y] when n is large.
"""

T3B_CODE = r"""
INCOME = rv.income_values()
EY = rv.expectation(INCOME, PI_REAL)


def income_sample(n: int, seed: int) -> np.ndarray:
    return INCOME[sim.sample_states(PI_REAL, n, sim.make_rng(seed))]


big = income_sample(100_000, SEED)
save(plots.plot_running_average(big, EY, "Sample mean of income vs E[Y]", "Monthly income (USD)"),
     "fig03b_mean_vs_expectation")
record(income_expectation=EY, income_sample_mean_100k=float(big.mean()))


def compare_mean(n: int, seed: int) -> None:
    sample = income_sample(n, seed)
    print(f"E[Y] = ${EY:,.2f}   sample mean (n={n:,}) = ${sample.mean():,.2f}   difference = ${sample.mean() - EY:+,.2f}")
    show(plots.plot_running_average(sample, EY, "Sample mean of income vs E[Y]", "Monthly income (USD)"))


widgets.interact(compare_mean,
                 n=widgets.SelectionSlider(options=[10, 100, 1_000, 10_000, 100_000], value=10_000, description="n people"),
                 seed=widgets.IntText(SEED, description="Seed"));
"""

T4_MD = r"""
<a id="t4"></a>
## [Topic 4] Variance and standard deviation
Var(V) = E[(V − E[V])²] measures spread; σ = √Var has the same units as V.
"""

T4_CODE = r"""
IND_U = rv.indicator_values("U")
spread = pd.DataFrame([
    {"random variable": "Y = income (USD)", "E": EY, "Var": rv.variance(INCOME, PI_REAL), "sigma": rv.standard_deviation(INCOME, PI_REAL)},
    {"random variable": "1{X = U} (Bernoulli)", "E": rv.expectation(IND_U, PI_REAL), "Var": rv.variance(IND_U, PI_REAL), "sigma": rv.standard_deviation(IND_U, PI_REAL)},
    {"random variable": "T = months unemployed (Geometric)", "E": rv.geometric_mean(P_EXIT), "Var": rv.geometric_variance(P_EXIT), "sigma": rv.geometric_variance(P_EXIT) ** 0.5},
])
display(spread.round(4))
exports.save_table(spread, "tab04_expectation_variance")
record(spread_table=spread.to_dict("records"))
"""

PART2_MD = r"""
# Part II – Multivariate, transformations and types
"""

T5_MD = r"""
<a id="t5"></a>
## [Topic 5] Joint distribution
Joint PMF of (X_t, X_t+1) = flow counts of normal years divided by the total. Adding a row or a column gives a **marginal**.
"""

T5_CODE = r"""
JOINT = rv.joint_from_counts(MODELS["normal"].flows.counts)
ROW_M, COL_M = rv.marginals(JOINT)
PRODUCT = np.outer(ROW_M, COL_M)
joint_table = pd.DataFrame(JOINT, index=[f"X_t={s}" for s in STATES], columns=[f"X_t+1={s}" for s in STATES])
joint_table["marginal X_t"] = ROW_M
display(joint_table.round(4))
print("Marginal of X_t+1:", np.round(COL_M, 4))
show_and_save(plots.plot_matrices({"Joint P(X_t, X_t+1)": JOINT, "Product of marginals": PRODUCT},
                                  "Joint distribution vs independence", fmt=".4f"), "fig05_joint_vs_product")
"""

T6_MD = r"""
<a id="t6"></a>
## [Topic 6] Independent random variables
Independent ⇔ joint = product of marginals in **every** cell. Our table is far from that: this month's state tells a lot about next month.

**Chi-square test.** Flows are in *thousands* over 30 years, so a test on them always says "dependent". We test a **simulated
sample of n people** instead, and report **Cramér's V** (0 = independent, 1 = fully dependent), which does not grow with n.
"""

T6_CODE = r"""
print(f"Largest relative gap between joint and product: {rv.max_independence_gap(JOINT):.1%}")


def chi_square_demo(n: int, seed: int) -> None:
    counts = rv.sample_joint_counts(JOINT, n, sim.make_rng(seed))
    r = rv.chi_square_independence(counts)
    decision = "reject independence" if r.p_value < 0.05 else "cannot reject independence"
    print(f"n = {n:,}: chi2 = {r.statistic:,.1f}, dof = {r.dof}, p-value = {r.p_value:.2e}, Cramér's V = {r.cramers_v:.3f} -> {decision}")


chi = rv.chi_square_independence(rv.sample_joint_counts(JOINT, 1_000, sim.make_rng(SEED)))
record(independence_gap=rv.max_independence_gap(JOINT), chi2_n1000=chi.statistic, chi2_p_value=chi.p_value, cramers_v=chi.cramers_v)
widgets.interact(chi_square_demo,
                 n=widgets.SelectionSlider(options=[30, 100, 1_000, 10_000], value=1_000, description="n people"),
                 seed=widgets.IntText(SEED, description="Seed"));
"""

T6B_MD = r"""
**Cov = 0 does NOT mean independent.** D = change in a worker's hours (−1, 0, +1, equally likely) and S = D² (size of the change).
S is fully decided by D, but Cov(D, S) = 0. Independence ⇒ Cov = 0, but not the other way.
"""

T6B_CODE = r"""
ex = rv.zero_covariance_example()
cov_table = pd.DataFrame(ex.joint, index=[f"D={x:+.0f}" for x in ex.x_values], columns=[f"S={y:.0f}" for y in ex.y_values])
display(cov_table.round(3))
print(f"Cov(D, S) = {ex.covariance:.3f}   but largest gap from independence = {rv.max_independence_gap(ex.joint):.0%}")
"""

T7_MD = r"""
<a id="t7"></a>
## [Topic 7] Function of a random variable ★
**Y = g(X)** = income by state is a function of X. A nonlinear example: unemployment benefits stop after a **cap**:
**g(T) = \$2,000 × min(T, cap)**. Because g bends (it is concave), **E[g(T)] ≤ g(E[T])** (Jensen's inequality):
we cannot plug the average spell into g. **Move the cap**: the gap is small at 6 months (most spells are short) and large at 1–2 months.
"""

T7_CODE = r"""
CAPS = np.arange(1, 13)
E_OF_G = np.array([rv.expected_capped_benefit(P_EXIT, c) for c in CAPS])
G_OF_E = np.array([rv.capped_benefit(rv.geometric_mean(P_EXIT), c) for c in CAPS])
save(plots.plot_jensen(CAPS, E_OF_G, G_OF_E, "Benefits: E[g(T)] vs g(E[T])"), "fig07_jensen")
jensen_table = pd.DataFrame({"cap (months)": CAPS, "E[g(T)]": E_OF_G, "g(E[T])": G_OF_E, "gap %": (G_OF_E / E_OF_G - 1) * 100})
exports.save_table(jensen_table, "tab07_jensen", digits=1)
record(jensen_cap6={"E_g_T": E_OF_G[5], "g_E_T": G_OF_E[5]})


def jensen_demo(cap: int) -> None:
    e_g, g_e = rv.expected_capped_benefit(P_EXIT, cap), rv.capped_benefit(rv.geometric_mean(P_EXIT), cap)
    print(f"cap = {cap} months:  E[g(T)] = ${e_g:,.0f}   g(E[T]) = ${g_e:,.0f}   gap = {g_e / e_g - 1:.1%}")
    show(plots.plot_jensen(CAPS, E_OF_G, G_OF_E, "Benefits: E[g(T)] vs g(E[T])"))


widgets.interact(jensen_demo, cap=widgets.IntSlider(rv.DEFAULT_BENEFIT_CAP_MONTHS, 1, 12, description="Cap (months)", style=WIDE));
"""

T8_MD = r"""
<a id="t8"></a>
## [Topic 8] Discrete random variables in general: Geometric duration
Each month an unemployed person leaves U with probability **p = P(U→E) + P(U→N)**. The number of months in U is
**T ~ Geometric(p)**, with **E[T] = 1/p**.

**Why is the real average (UEMPMEAN) much longer?** (1) BLS measures people *still* unemployed, and long spells are
over-represented in that group; (2) we count leaving to N as an exit; (3) in reality the chance of finding a job falls the
longer you wait — but a Markov chain has **no memory**, so it cannot see this.
"""

T8_CODE = r"""
ET_MONTHS = rv.geometric_mean(P_EXIT)
UEMPMEAN_NORMAL = data.period_slice(df, data.PERIODS["normal"])[data.MEAN_WEEKS_UNEMPLOYED_SERIES].mean()
DURATIONS = sim.simulate_unemployment_durations(P_NORMAL, 20_000, sim.make_rng(SEED))
print(f"p = {P_EXIT:.4f}   E[T] = 1/p = {ET_MONTHS:.2f} months = {rv.months_to_weeks(ET_MONTHS):.1f} weeks")
print(f"Simulated mean (20,000 people) = {DURATIONS.mean():.2f} months")
print(f"Real average weeks unemployed (UEMPMEAN, 1990-2019) = {UEMPMEAN_NORMAL:.1f} weeks")
record(exit_probability=P_EXIT, expected_duration_months=ET_MONTHS, expected_duration_weeks=rv.months_to_weeks(ET_MONTHS),
       simulated_duration_mean=float(DURATIONS.mean()), uempmean_normal_weeks=UEMPMEAN_NORMAL)
"""

T9_MD = r"""
<a id="t9"></a>
## [Topic 9] Continuous random variables: Exponential duration
If we measure time exactly (not in whole months), the waiting time is **Exponential(λ)** with λ = −ln(1 − p).
Then P(T > k) is the same for both models at whole months: **the Geometric is the Exponential rounded up**.
"""

T9_CODE = r"""
RATE = rv.exponential_rate(P_EXIT)
K = np.arange(1, 13)
X = np.linspace(0, 12, 300)
print(f"lambda = {RATE:.4f} per month   E[T_exp] = 1/lambda = {rv.exponential_mean(RATE):.2f} months (vs Geometric {ET_MONTHS:.2f})")
print(f"P(T > 6 months): Geometric {1 - rv.geometric_cdf(6, P_EXIT):.4f} = Exponential {1 - rv.exponential_cdf(6, RATE):.4f}")
show_and_save(plots.plot_duration_models(K, rv.geometric_pmf(K, P_EXIT), X, rv.exponential_pdf(X, RATE), DURATIONS,
                                         "Unemployment duration: Geometric, Exponential, simulation"), "fig08_09_durations")
record(exponential_rate=RATE, exponential_mean_months=rv.exponential_mean(RATE))
"""

T10_MD = r"""
<a id="t10"></a>
## [Topic 10] Cumulative distribution function (CDF)
F(x) = P(X ≤ x). For a discrete variable it is a **staircase**; for a continuous one it is a smooth curve. Both go from 0 to 1.
"""

T10_CODE = r"""
x_income = np.linspace(-500, 6000, 1000)
show_and_save(plots.plot_cdfs({"F_Y(x), income (step CDF)": (x_income, rv.step_cdf(x_income, INCOME, PI_REAL), "default")},
                              "CDF of monthly income Y", "Income x (USD)"), "fig10_cdf_income")
x_emp, f_emp = rv.empirical_cdf(DURATIONS)
x_months = np.linspace(0, 12, 400)
show_and_save(plots.plot_cdfs({
    "Geometric (theory)": (x_months, rv.geometric_cdf(np.floor(x_months), P_EXIT), "default"),
    "Exponential (theory)": (x_months, rv.exponential_cdf(x_months, RATE), "default"),
    "Simulated (empirical)": (x_emp[x_emp <= 12], f_emp[x_emp <= 12], "steps-post")},
    "CDF of unemployment duration T", "Months x"), "fig10_cdf_duration")
"""

CELLS_PART1 = [
    ("md", COVER), ("md", TOC), ("md", SETUP_MD), ("code", SETUP_CODE), ("code", IMPORTS_CODE),
    ("md", DATA_MD), ("code", DATA_CODE), ("code", MODELS_CODE),
    ("md", PART1_MD), ("md", T1_MD), ("code", T1_CODE), ("md", T2_MD), ("code", T2_CODE),
    ("md", T3A_MD), ("code", T3A_CODE), ("md", T3B_MD), ("code", T3B_CODE), ("md", T4_MD), ("code", T4_CODE),
    ("md", PART2_MD), ("md", T5_MD), ("code", T5_CODE), ("md", T6_MD), ("code", T6_CODE),
    ("md", T6B_MD), ("code", T6B_CODE), ("md", T7_MD), ("code", T7_CODE), ("md", T8_MD), ("code", T8_CODE),
    ("md", T9_MD), ("code", T9_CODE), ("md", T10_MD), ("code", T10_CODE),
]
