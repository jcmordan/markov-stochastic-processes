"""Build the presentation (PowerPoint) from outputs/: figures (PNG) and numbers (results.json).

Each slide function draws one slide and adds speaker notes in simple English.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

from markov_labor import STATES
from markov_labor.exports import FIGURES_DIR
from markov_labor.report import SLIDES_PPTX
from markov_labor.report import numbers as nb
from markov_labor.report.slides_layout import (
    BLUE, INK, INK_SECONDARY, LEFT_HALF, LEFT_THIRD, PERIOD_RGB, RIGHT_HALF,
    RIGHT_TWO_THIRDS, STATE_RGB, TITLE_FONT, Box, add_big_number, add_bullets, add_color_block,
    add_footer, add_image, add_notes, add_table, add_text, add_title, blank_slide, new_presentation,
)

COLAB_URL = "colab.research.google.com/github/jcmordan/markov-stochastic-processes/blob/main/demo.ipynb"
REPO_URL = "github.com/jcmordan/markov-stochastic-processes"
MEMBERS = [
    ("Jhonatan Inoa Otero", "100801326"),
    ("Juan Carlos Mordan", "CF5810"),
    ("Rafael Guitian Terrero", "100834627"),
    ("Marvin de la Cruz", "100839170"),
    ("Jesus Adalberto Rivera Martínez", "100834304"),
]
N = dict[str, str]  # the named numbers
BAR_LEFT, BAR_WIDTH = 1.2, 10.9  # inverse-transform diagram (inches)
EXAMPLE_U = 0.62  # example uniform draw; it falls in the U block of the U row


def fig(name: str) -> Path:
    return FIGURES_DIR / f"{name}.png"


# ---------------------------------------------------------------------------
# Slides
# ---------------------------------------------------------------------------

def slide_cover(prs, n: N) -> None:
    s = blank_slide(prs)
    center = PP_ALIGN.CENTER
    add_text(s, Box(0.6, 0.35, 12.13, 0.45), "UNIVERSIDAD AUTÓNOMA DE SANTO DOMINGO", 18, bold=True,
             font=TITLE_FONT, align=center)
    add_text(s, Box(0.6, 0.8, 12.13, 0.7),
             "Faculty of Sciences – School of Computer Science\nMaster's in Data Science and Artificial Intelligence",
             13, font=TITLE_FONT, align=center)
    add_text(s, Box(0.6, 1.65, 12.13, 0.4),
             "Introduction to Probability Distributions for Data Science and AI — EST-8515", 15,
             font=TITLE_FONT, align=center)
    add_text(s, Box(0.6, 2.1, 12.13, 0.8), "Final Project 1", 40, bold=True, color=BLUE, font=TITLE_FONT, align=center)
    add_text(s, Box(0.6, 2.9, 12.13, 0.5), "Markov Chains on the US Job Market", 24, font=TITLE_FONT, align=center)
    add_text(s, Box(0.6, 3.45, 12.13, 0.4),
             "Random variables, linear algebra and Markov processes applied to labor force flows",
             13, font=TITLE_FONT, color=INK_SECONDARY, align=center)
    add_text(s, Box(0.6, 3.95, 12.13, 0.6), "Group: Neural Minds (#5)\nTeacher: Ing. Rubén Darío Estrella",
             13, font=TITLE_FONT, align=center)
    add_table(s, Box(4.0, 4.7, 5.33, 1.95), [("Member", "Student ID"), *MEMBERS], size=11, col_widths=(3.6, 1.73))
    add_text(s, Box(0.6, 6.85, 12.13, 0.4), "Santo Domingo, D. N. — December 2026", 12, font=TITLE_FONT, align=center)
    add_notes(s, """
Good evening. We are group Neural Minds, number 5. Our project is "Markov Chains on the US Job Market".
We use real government data to model how people move between three states: employed, unemployed and
not in the labor force. In 15 minutes we explain the theory, and then we show the live Python demo.""")


def slide_story(prs, n: N) -> None:
    s = blank_slide(prs)
    add_title(s, "One question, three answers")
    add_text(s, Box(0.6, 1.4, 12.13, 0.6),
             "If we know the monthly chances of moving between E, U and N, how well can we describe the job market?",
             18, color=INK_SECONDARY)
    tiles = [
        ("LEARN · 1990–2019", n["RModelRateNormal"], f"model long-run unemployment\nreality: {n['RRealRateNormal']}", PERIOD_RGB["normal"]),
        ("BREAK · April 2020", n["RAprilForecast"], f"model forecast\nreality: {n['RAprilActual']}", PERIOD_RGB["covid"]),
        ("RECOVER · 2022–2026", n["RModelRateRecovery"], f"model long-run unemployment\nreality: {n['RRealRateRecovery']}", PERIOD_RGB["recovery"]),
    ]
    for k, (head, value, label, color) in enumerate(tiles):
        left = 0.6 + k * 4.1
        add_text(s, Box(left, 2.5, 3.9, 0.5), head, 18, bold=True, color=color, align=PP_ALIGN.CENTER)
        add_big_number(s, Box(left, 3.0, 3.9, 2.4), value, label, color)
    add_text(s, Box(0.6, 5.9, 12.13, 0.8),
             "A simple 3 × 3 matrix works very well in normal times — and fails exactly when the rules change.",
             18, bold=True, align=PP_ALIGN.CENTER)
    add_notes(s, f"""
This is our whole story in three numbers. First we LEARN: with the rules of 1990 to 2019 the model predicts
{n['RModelRateNormal']} unemployment in the long run, and reality was {n['RRealRateNormal']}. Then COVID BREAKS the
model: it predicted {n['RAprilForecast']} for April 2020, but the real rate was {n['RAprilActual']}. Finally the market
RECOVERS with new rules: {n['RModelRateRecovery']} against {n['RRealRateRecovery']}. The rest of the talk explains how we got
these numbers and the 20 topics behind them.""")


def slide_data(prs, n: N) -> None:
    s = blank_slide(prs)
    add_title(s, "The data: who moves where, every month", "Data")
    add_bullets(s, LEFT_HALF, [
        "Source: BLS Current Population Survey (≈60,000 homes per month), published on FRED",
        "Each adult is in one state:",
        "  E = Employed · U = Unemployed (looking) · N = Not in the labor force",
        "Flows: thousands of people who moved from state i to state j in one month (9 series)",
        f"{n['RDataFirst']} – {n['RDataLast']} · {n['RMonthsSkippedTotal']} empty months skipped (2025 shutdown)",
        "Saved snapshot → the demo works without internet",
    ], size=19)
    for k, state in enumerate(STATES):
        add_color_block(s, Box(7.0 + k * 1.95, 2.0, 1.75, 1.1), STATE_RGB[state], state)
    add_text(s, Box(6.6, 3.4, 6.1, 2.8),
             "Flows → probabilities:\nP[i, j] = people who moved i → j\n÷ all people who started in i",
             20, color=INK, align=PP_ALIGN.CENTER)
    add_notes(s, f"""
Our data comes from the Bureau of Labor Statistics. Every month they interview about sixty thousand homes.
Because the same people are interviewed in consecutive months, BLS can count how many moved from one
state to another. These nine "flow" series are our raw material. We have data from {n['RDataFirst']} to
{n['RDataLast']}. Three months are empty, mainly because of the 2025 government shutdown, and we skip them.
To get probabilities, we divide each count by the total of its row.""")


def slide_rv(prs, n: N) -> None:
    s = blank_slide(prs)
    add_title(s, "A random adult is a random variable", "Topics 1–2")
    add_bullets(s, LEFT_THIRD, [
        "X_t = labor state of a random adult in month t",
        "Values: {E, U, N} (a finite random variable)",
        f"PMF from real data ({n['RPmfMonth']}):",
        f"  P(E) = {n['RPmfE']}",
        f"  P(U) = {n['RPmfU']}",
        f"  P(N) = {n['RPmfN']}",
        "Values ≥ 0 and add up to 1",
    ], size=19)
    add_image(s, fig("fig02_pmf_latest"), RIGHT_TWO_THIRDS)
    add_notes(s, """
Topic 1: a random variable gives a value to each result of an experiment. Our experiment is "pick a random
adult"; the value is their labor state. Topic 2: the probability mass function lists the probability of each
value. From the real data, most adults are employed, a small share is unemployed, and about 38 percent are
not in the labor force. The probabilities are non-negative and add up to one.""")


def slide_expectation(prs, n: N) -> None:
    s = blank_slide(prs)
    add_title(s, "Expectation, a fair game, and spread", "Topics 3–4")
    add_bullets(s, LEFT_HALF, [
        "Income Y = g(X): E $5,000 · U $2,000 · N $0 (illustrative)",
        f"E[Y] = {n['RIncomeE']}, σ = {n['RIncomeSigma']}",
        f"Mean of 100,000 simulated adults: {n['RIncomeSample']} (3b: mean ≠ expectation, but close)",
        "Insurance as a bet (3a): pay c per month, get B if you lose your job",
        f"  q = P(E→U) = {n['RQJobLoss']},  B = {n['RPayout']}",
        "  fair game ⇔ E[gain] = q·B − c = 0  ⇒  c* = q·B",
        "Bernoulli 1{X = U}: Var = p(1 − p)",
    ], size=18)
    add_big_number(s, Box(7.0, 1.9, 5.5, 2.2), n["RFairPremium"], "fair monthly premium c*")
    add_text(s, Box(7.0, 4.4, 5.5, 1.6),
             "Charge more than c* → the insurer has a positive expected advantage (like a casino's house edge).",
             17, color=INK_SECONDARY, align=PP_ALIGN.CENTER)
    add_notes(s, f"""
Topic 3: the expectation is the long-run average. With our illustrative incomes, the expected monthly income
is {n['RIncomeE']}. 3b: when we simulate 100,000 adults, the sample mean is {n['RIncomeSample']} — close to, but not equal
to, the expectation. 3a: we see unemployment insurance as a bet. A worker loses the job next month with
probability {n['RQJobLoss']}. If the benefit is {n['RPayout']}, the fair premium is q times B, {n['RFairPremium']} per month.
Topic 4: the variance and the standard deviation measure the spread.""")


def slide_joint(prs, n: N) -> None:
    s = blank_slide(prs)
    add_title(s, "This month and next month are NOT independent", "Topics 5–6")
    add_image(s, fig("fig05_joint_vs_product"), Box(0.6, 1.4, 7.4, 4.0))
    add_bullets(s, Box(8.2, 1.5, 4.55, 5.2), [
        "Joint: P(X_t = i, X_t+1 = j)",
        "Independent ⇔ joint = product of marginals",
        f"Cell (U, U): {n['RIndepGap']}× larger than independence",
        f"χ² = {n['RChiSq']} (n = 1,000), p ≈ {n['RChiP']}",
        f"Cramér's V = {n['RCramersV']}",
        "Cov = 0 does not mean independent: D ∈ {−1, 0, 1}, S = D²",
    ], size=17)
    add_text(s, Box(0.6, 5.6, 7.4, 1.0),
             "This dependence is exactly the information a Markov chain uses.", 17, bold=True)
    add_notes(s, """
Topic 5: the joint distribution of this month and next month comes from the flow table. Topic 6: if the two
months were independent, the joint table would equal the product of its marginals. It does not. The chance
of being unemployed two months in a row is about 13 times larger than independence predicts. The chi-square
test rejects independence strongly. And a warning: covariance zero does not mean independent. If D is -1, 0
or 1 and S is D squared, their covariance is zero, but S depends completely on D.""")


def slide_jensen(prs, n: N) -> None:
    s = blank_slide(prs)
    add_title(s, "Function of a random variable: Jensen", "Topic 7")
    add_bullets(s, LEFT_HALF, [
        "Benefits stop after a cap: g(T) = $2,000 × min(T, cap)",
        "g bends (concave) ⇒ Jensen: E[g(T)] ≤ g(E[T])",
        f"Cap = 6 months: E[g(T)] = {n['RJensenEG']}",
        f"g(E[T]) = {n['RJensenGE']} → {n['RJensenGap']} too high",
        "Short caps: big gap. Long caps: the cap almost never binds",
        "Lesson: never plug the average into a nonlinear function",
    ], size=19)
    add_image(s, fig("fig07_jensen"), RIGHT_HALF)
    add_notes(s, f"""
Topic 7 is about functions of random variables. Unemployment benefits stop after a maximum number of months,
so the total benefit is 2,000 dollars times the minimum of the duration and the cap. This function bends, so
the average of g is smaller than g of the average. With a 6-month cap the true expected cost is {n['RJensenEG']},
but if we plug the average duration into g we get {n['RJensenGE']}. In the demo we move the cap with a slider.""")


def slide_durations(prs, n: N) -> None:
    s = blank_slide(prs)
    add_title(s, "How long does unemployment last?", "Topics 8–10")
    add_bullets(s, LEFT_THIRD, [
        f"Leave U each month with p = {n['RExitP']}",
        f"Discrete: T ~ Geometric, E[T] = 1/p = {n['RETMonths']} months",
        f"Continuous: Exponential, λ = {n['RExpRate']}",
        "Same P(T > k) at whole months",
        "CDF: staircase vs smooth curve",
        f"Real average (UEMPMEAN): {n['RUempmean']} weeks vs model {n['RETWeeks']} weeks",
        "  why: no memory in the model; long spells over-counted",
    ], size=17)
    add_image(s, fig("fig08_09_durations"), RIGHT_TWO_THIRDS)
    add_notes(s, f"""
Topic 8: each month an unemployed person leaves unemployment with probability {n['RExitP']}. The number of months
is Geometric, with mean one over p, about {n['RETMonths']} months. Topic 9: if we measure time exactly, we get the
Exponential distribution, its continuous version. Topic 10: the CDF of the Geometric is a staircase and the
Exponential CDF is smooth; they meet at whole months. But the real average is {n['RUempmean']} weeks, much longer:
the Markov model has no memory, and in reality the chance of finding a job falls the longer you wait.""")


def slide_randomness(prs, n: N) -> None:
    s = blank_slide(prs)
    add_title(s, "How the computer makes randomness", "Topic 13")
    add_bullets(s, Box(0.6, 1.45, 12.13, 2.0), [
        f"Pseudo-random generator PCG64 (NumPy) with a fixed seed = {n['RSeed']} → same seed, same results",
        "Inverse transform: draw u ~ Uniform(0, 1), pick the first state whose cumulative probability is > u",
    ], size=19)
    widths = [float(n[f"RPNormalU{b}"]) for b in STATES]
    left = BAR_LEFT
    for state, width in zip(STATES, widths):
        add_color_block(s, Box(left, 3.9, width * BAR_WIDTH, 1.0), STATE_RGB[state], f"{state}  {width:.3f}")
        left += width * BAR_WIDTH
    add_text(s, Box(0.6, 3.45, 12.13, 0.4), "From U, next month:", 16, color=INK_SECONDARY)
    add_text(s, Box(BAR_LEFT - 0.3, 5.0, 0.6, 0.4), "0", 14, color=INK_SECONDARY, align=PP_ALIGN.CENTER)
    add_text(s, Box(BAR_LEFT + BAR_WIDTH - 0.3, 5.0, 0.6, 0.4), "1", 14, color=INK_SECONDARY, align=PP_ALIGN.CENTER)
    u_x = BAR_LEFT + EXAMPLE_U * BAR_WIDTH
    marker = s.shapes.add_connector(1, Inches(u_x), Inches(3.75), Inches(u_x), Inches(5.05))
    marker.line.color.rgb = INK
    marker.line.width = Pt(3)
    add_text(s, Box(u_x - 0.8, 5.0, 1.6, 0.4), f"u = {EXAMPLE_U}", 14, bold=True, align=PP_ALIGN.CENTER)
    add_text(s, Box(0.6, 5.6, 12.13, 0.9),
             f"Example: u = {EXAMPLE_U} falls in the U block → the person stays unemployed next month.", 18,
             bold=True, align=PP_ALIGN.CENTER)
    add_notes(s, f"""
Topic 13: computers make pseudo-random numbers with a formula. We use the PCG64 generator with seed {n['RSeed']}.
Same seed, same numbers, so anyone can repeat our results — the notebook checks this. To simulate the next
month we use inverse transform sampling: from U, the cumulative probabilities split the line from 0 to 1 into
three blocks. We draw a uniform number u and see which block it falls in.""")


def slide_lln(prs, n: N) -> None:
    s = blank_slide(prs)
    add_title(s, "Law of Large Numbers — and no 'compensation'", "Topic 12")
    add_image(s, fig("fig12_lln"), Box(0.6, 1.4, 7.4, 3.9))
    add_image(s, fig("fig12_no_compensation"), Box(8.2, 1.4, 4.55, 3.9))
    add_bullets(s, Box(0.6, 5.45, 12.13, 1.4), [
        f"One person, 200,000 months: share in U = {n['RLLNShare']} → π_U = {n['RPiUNormal']}",
        f"After 1, 3 or 5 months unemployed: still {n['RStayA']}, {n['RStayC']}, {n['RStayE']} stay — streaks are diluted, not paid back",
    ], size=17)
    add_notes(s, """
Topic 12: the Law of Large Numbers says the sample average gets close to the expected value. One simulated
person, followed for 200,000 months, spends almost exactly the stationary share of time unemployed. But the
law does NOT say that bad luck must be compensated soon — that is the gambler's fallacy. On the right: after
1, 3 or 5 months unemployed in a row, the chance to stay unemployed is the same. Old streaks are not
corrected; they are just diluted by many new months.""")


def slide_clt(prs, n: N) -> None:
    s = blank_slide(prs)
    add_title(s, "Central Limit Theorem and Monte Carlo error", "Topic 11")
    add_image(s, fig("fig11_clt"), Box(0.6, 1.4, 8.2, 3.3))
    add_image(s, fig("fig_mc_error"), Box(9.0, 1.4, 3.75, 3.3))
    add_bullets(s, Box(0.6, 4.95, 12.13, 1.9), [
        f"Average of n people over 12 months: spread {n['RCLTStdA']} (n = 1) → {n['RCLTStdB']} (n = 10) → {n['RCLTStdC']} (n = 100)",
        "Skewed for one person, Normal for many: spread falls like σ/√n",
        f"Monte Carlo: error {n['RMCRmseFirst']} → {n['RMCRmseLast']} when n grows ×256 (√256 = 16)",
    ], size=17)
    add_notes(s, """
Topic 11: the Central Limit Theorem. One person's share of months unemployed is very skewed: most people are
never unemployed in a year. But the average of many people looks Normal, and its spread falls like sigma over
the square root of n. The same rule controls our Monte Carlo error: to make the error 2 times smaller we need
4 times more simulated people. The log-log chart shows the measured error on top of the theory line.""")


def slide_linear_algebra(prs, n: N) -> None:
    s = blank_slide(prs)
    add_title(s, "Linear algebra: vectors, matrices, products", "Topics 14–17")
    add_bullets(s, LEFT_HALF, [
        "Distribution = row vector π = [π_E, π_U, π_N]",
        "Rules = square 3 × 3 matrix P; P⁰ = I; Pᵗ = moves in t months",
        "(AB)ᵢⱼ = Σₖ Aᵢₖ Bₖⱼ — coded by hand with 3 loops",
        f"Hand-made vs NumPy @: difference {n['RMatmulDiff']} (rounding only)",
        "Probability vector: πᵢ ≥ 0, Σ πᵢ = 1",
        "Stochastic matrix: every row is a probability vector",
        "Checked with a tolerance (1e-9), never with ==",
    ], size=18)
    rows = [("P normal", "→ E", "→ U", "→ N")]
    rows += [(f"from {a}", *(n[f"RPNormal{a}{b}"] for b in STATES)) for a in STATES]
    add_table(s, Box(7.0, 2.2, 5.6, 2.2), rows, size=16)
    add_text(s, Box(7.0, 4.6, 5.6, 1.2), "Each row adds up to 1.\nThe diagonal is large: most people stay.",
             17, color=INK_SECONDARY, align=PP_ALIGN.CENTER)
    add_notes(s, f"""
Topics 14 to 17. We write the distribution as a row vector and the rules as a square matrix. Powers of P give
the probabilities of moving in t months, and P to the zero is the identity. We programmed matrix
multiplication by hand with three loops and compared it with NumPy: the difference is about {n['RMatmulDiff']},
just rounding. Every function checks that vectors are probability vectors and that matrices are stochastic —
non-negative, rows adding up to one — always with a small tolerance.""")


def slide_transition(prs, n: N) -> None:
    s = blank_slide(prs)
    add_title(s, "Transition matrix P for each period", "Topic 18")
    add_image(s, fig("fig18_transition_matrices"), Box(0.6, 1.4, 12.13, 4.3))
    add_text(s, Box(0.6, 5.85, 12.13, 1.0),
             "P[i, j] = (people who moved i → j) ÷ (all who started in i) — the maximum likelihood estimate",
             18, bold=True, align=PP_ALIGN.CENTER)
    add_notes(s, f"""
Topic 18: the transition matrix. We add up the monthly flows of each period and divide each row by its total.
This is the maximum likelihood estimate. In normal years, {n['RPNormalEE']} of employed people stay employed; only
{n['RPNormalUU']} of the unemployed stay unemployed — unemployment is short. During COVID, job loss went up; in the
recovery, job loss is the lowest of the three periods.""")


def slide_learn(prs, n: N) -> None:
    s = blank_slide(prs)
    add_title(s, "LEARN: every start leads to the same π", "Topics 19–20")
    add_image(s, fig("fig20_convergence_starts"), RIGHT_TWO_THIRDS)
    add_bullets(s, LEFT_THIRD, [
        "π(t) = π(0) Pᵗ",
        f"Regular: P^k > 0 with k = {n['RRegularKNormal']}",
        "⇒ one stationary π with πP = π",
        "Solved 2 ways (eigenvector, linear system): same answer",
        f"|λ₂| = {n['RLambdaNormal']}: within 1% after {n['RMixNormal']} months",
        f"Long-run unemployment {n['RModelRateNormal']} vs real {n['RRealRateNormal']}",
    ], size=18)
    add_notes(s, f"""
Topics 19 and 20. The distribution moves forward with pi of t equals pi of zero times P to the t. Our matrix is
regular, so there is exactly one stationary distribution, and every start converges to it: everyone
employed, everyone unemployed, or equal shares — all end at the same place. We solved pi P equals pi in two
ways and got the same answer. The second eigenvalue, {n['RLambdaNormal']}, sets the speed. The long-run unemployment rate
is {n['RModelRateNormal']}, and the real average was {n['RRealRateNormal']}. The model learned the normal rules.""")


def slide_break(prs, n: N) -> None:
    s = blank_slide(prs)
    add_title(s, "BREAK: COVID changed the rules", "Topic 19")
    add_image(s, fig("fig19_covid_forecast"), Box(0.6, 1.4, 7.6, 4.1))
    add_image(s, fig("fig_monthly_e_to_u"), Box(8.4, 1.4, 4.35, 4.1))
    add_bullets(s, Box(0.6, 5.65, 12.13, 1.2), [
        f"April 2020: forecast {n['RAprilForecast']} vs real {n['RAprilActual']} · monthly P(E→U) peaked at {n['RPeakEU']}",
        "The model assumes the same P every month (time-homogeneity). COVID broke that assumption.",
    ], size=17)
    add_notes(s, f"""
Now we BREAK the model. We start from the real situation in February 2020 and forecast with the normal rules.
The forecast for April 2020 is {n['RAprilForecast']}; reality was {n['RAprilActual']}. The model is not wrong about
the old rules — the rules changed. On the right, the monthly probability of losing a job: flat for 30 years,
then a spike to {n['RPeakEU']} in April 2020. A Markov chain with one matrix assumes this line is flat.""")


def slide_recover(prs, n: N) -> None:
    s = blank_slide(prs)
    add_title(s, "RECOVER: new rules after 2022", "Topic 20")
    add_image(s, fig("fig20_stationary_by_period"), RIGHT_TWO_THIRDS)
    add_bullets(s, LEFT_THIRD, [
        f"Recovery P: lowest job loss ({n['RPRecoveryEU']})",
        f"Long-run unemployment {n['RModelRateRecovery']} vs real {n['RRealRateRecovery']}",
        f"More people in N after 2020 ({n['RPiRecoveryN']} vs {n['RPiNormalN']})",
        "New period → new matrix → model works again",
    ], size=18)
    add_notes(s, f"""
Finally the market RECOVERS. With the matrix of 2022 to today, the long-run unemployment rate is
{n['RModelRateRecovery']}, very close to the real {n['RRealRateRecovery']}. Job loss is now the lowest of the three periods.
The share of people not in the labor force is higher than before 2020, which fits an older population.
Lesson: when the rules change, we must estimate a new matrix.""")


def slide_sensitivity(prs, n: N) -> None:
    s = blank_slide(prs)
    add_title(s, "Sensitivity and limitations")
    add_image(s, fig("fig_sensitivity"), LEFT_HALF)
    add_bullets(s, RIGHT_HALF, [
        f"P(E→U) {n['RSensLowFactor']} → {n['RSensLow']}; {n['RSensHighFactor']} → {n['RSensHigh']} (base {n['RSensBase']})",
        "Limitations:",
        "  No memory: real job finding falls with time",
        "  One P per period: cannot see sudden shocks",
        "  One chain for everybody (age, education differ)",
        "  Survey errors create false moves (U ↔ N)",
        "  Incomes and cap are illustrative values",
    ], size=18)
    add_notes(s, f"""
Sensitivity: if the probability of losing a job goes up by 20 percent, long-run unemployment goes from
{n['RSensBase']} to {n['RSensHigh']}. Small changes in job loss matter a lot. Limitations: the chain has no memory, one
matrix per period cannot see shocks, everybody shares one matrix, the survey has measurement errors, and
our income values are illustrative. These are the places where a better model would start.""")


def slide_conclusions(prs, n: N) -> None:
    s = blank_slide(prs)
    add_title(s, "Conclusions and links to AI")
    add_bullets(s, LEFT_HALF, [
        "A 3 × 3 Markov chain matches long-run unemployment in stable times",
        "Linear algebra explains why: regular P ⇒ unique π, speed = |λ₂|",
        "Simulation confirms every matrix result (LLN, CLT, 1/√n)",
        "Shocks break time-homogeneity → estimate new rules",
    ], size=19)
    add_bullets(s, RIGHT_HALF, [
        "AI and data science:",
        "  Hidden Markov models, n-gram language models",
        "  Distribution shift: a model trained on the past meets a new world (COVID)",
        "  PageRank and MCMC: stationary distributions and mixing time",
        "  Reinforcement learning: Markov decision processes",
        "  Risk: credit-rating transition matrices",
    ], size=18)
    add_notes(s, """
To conclude: a simple three-state Markov chain describes the job market very well in stable times, and linear
algebra tells us why and how fast it converges. Our simulations confirm the theory. The model breaks when the
rules change, which in AI we call distribution shift. The same tools appear in hidden Markov models,
language models, PageRank, MCMC, reinforcement learning and credit risk.""")


def slide_demo(prs, n: N) -> None:
    s = blank_slide(prs)
    add_title(s, "Live demo")
    add_text(s, Box(0.6, 1.7, 12.13, 0.8), "Open in Google Colab → Runtime → Run all", 28, bold=True,
             color=BLUE, align=PP_ALIGN.CENTER)
    add_text(s, Box(0.6, 2.6, 12.13, 0.6), COLAB_URL, 16, color=INK_SECONDARY, align=PP_ALIGN.CENTER)
    add_bullets(s, Box(2.5, 3.5, 8.5, 2.6), [
        "Widgets: period, month, start, sample size, seed",
        f"{n['RChecksPassed']} reproducible checks · 137 automatic tests",
        f"Code and data: {REPO_URL}",
    ], size=20)
    add_text(s, Box(0.6, 6.1, 12.13, 0.6), "Thank you — questions?", 24, bold=True, color=INK,
             align=PP_ALIGN.CENTER)
    add_notes(s, """
Now we switch to the live demo in Google Colab. We will show: the PMF slider, the fair premium game, the
benefit cap for Jensen, the LLN and CLT simulations, and the forecast that breaks in April 2020.
Every chart and number in these slides was produced by this same program.""")


SLIDES: list[Callable] = [
    slide_cover, slide_story, slide_data, slide_rv, slide_expectation, slide_joint, slide_jensen,
    slide_durations, slide_randomness, slide_lln, slide_clt, slide_linear_algebra, slide_transition,
    slide_learn, slide_break, slide_recover, slide_sensitivity, slide_conclusions, slide_demo,
]


def build_slides(output: Path = SLIDES_PPTX, results_path: Path | None = None) -> Path:
    """Build every slide from results.json and the PNG figures. Returns the .pptx path."""
    results = nb.load_results() if results_path is None else nb.load_results(results_path)
    numbers = nb.build_numbers(results)
    prs = new_presentation()
    for number, make_slide in enumerate(SLIDES, start=1):
        make_slide(prs, numbers)
        if number > 1:
            add_footer(prs.slides[-1], number)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    prs.save(output)
    return output
