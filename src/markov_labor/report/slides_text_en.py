"""English texts of the slides (titles, takeaways, bullets, key numbers and speaker notes).

texts(n) returns one dict per slide, keyed like the slide functions in slides.py (slide_story -> 'story').
Only words live here; layout lives in slides.py. slides_text_es.py must have exactly the same keys.
"""
from __future__ import annotations

from typing import Any


def texts(n: dict[str, str]) -> dict[str, dict[str, Any]]:
    return {
        "common": {
            "footer_left": "EST-8515 · Final Project 1 · Neural Minds",
            "footer_right": "UASD · Master's in Data Science and Artificial Intelligence",
        },
        "cover": {
            "kicker": "FINAL PROJECT 1",
            "title": "Markov Chains",
            "course": "Introduction to Probability Distributions for Data Science and AI",
            "project": "on the US Job Market",
            "story": "LEARN · BREAK · RECOVER",
            "group": "Group Neural Minds (#5)",
            "teacher": "Teacher: Ing. Rubén Darío Estrella",
            "members_header": ("Member", "Student ID"),
            "date": "Santo Domingo, D. N. — December 2026",
            "panel_caption": "P, normal years 1990–2019\n(row: this month · column: next month)",
            "notes": """
Good evening. We are group Neural Minds, number 5. Our project is "Markov Chains on the US Job Market".
We use real government data to model how people move between three states: employed, unemployed and
not in the labor force. In 15 minutes we explain the theory, and then we show the live Python demo.""",
        },
        "story": {
            "title": "One question, three answers",
            "takeaway": "If we know the monthly chances of moving between E, U and N, how well can we describe "
                        "the job market?",
            "tag": "Overview",
            "tiles": [
                ("LEARN · 1990–2019", n["RModelRateNormal"], "model long-run unemployment",
                 f"reality: {n['RRealRateNormal']}"),
                ("BREAK · April 2020", n["RAprilForecast"], "model forecast", f"reality: {n['RAprilActual']}"),
                ("RECOVER · 2022–2026", n["RModelRateRecovery"], "model long-run unemployment",
                 f"reality: {n['RRealRateRecovery']}"),
            ],
            "punchline": "A simple 3 × 3 matrix works very well in normal times — and fails exactly when "
                         "the rules change.",
            "notes": f"""
This is our whole story in three numbers. First we LEARN: with the rules of 1990 to 2019 the model predicts
{n['RModelRateNormal']} unemployment in the long run, and reality was {n['RRealRateNormal']}. Then COVID BREAKS the
model: it predicted {n['RAprilForecast']} for April 2020, but the real rate was {n['RAprilActual']}. Finally the market
RECOVERS with new rules: {n['RModelRateRecovery']} against {n['RRealRateRecovery']}. The rest of the talk explains how we got
these numbers and the 20 topics behind them.""",
        },
        "coverage": {
            "title": "The 20 topics: where to find them",
            "takeaway": "Five blocks of the assignment, each one shown with the job market data",
            "tag": "Map",
            "header": ("Block", "Topics", "What we show on the job market", "Slides"),
            "blocks": [
                ("I. Random variable fundamentals",
                 "X_t, PMF, E[Y] vs sample mean, fair insurance premium, Var and σ"),
                ("II. Multivariate, transformations, types",
                 "Joint table, χ² and Cov = 0 ≠ independence, Jensen, Geometric vs Exponential, CDF"),
                ("III. Asymptotics and randomness",
                 "PCG64 + seed, inverse transform, LLN without compensation, CLT, error ~ 1/√n"),
                ("IV. Linear algebra", "Row vector π, square P and Pᵗ, hand-made matmul, stochastic checks"),
                ("V. Markov chains and stationarity",
                 "P by period, π(t) = π(0)Pᵗ, regularity, unique π from any start"),
            ],
            "footnote": "Every topic is also in the paper (Sec. II, Table I) and in the notebook (one section per topic).",
            "notes": """
This map shows the five blocks of the assignment and the twenty topics. For each block we say what we show
with the job market data and on which slides. The same twenty topics are developed in Section 2 of the paper,
and the notebook has one section per topic, so the grader can follow each topic from theory to code to result.""",
        },
        "data": {
            "title": "The data: who moves where, every month",
            "takeaway": "Official labor force flows from the US Bureau of Labor Statistics, published on FRED",
            "tag": "Data",
            "bullets": [
                "Source: BLS Current Population Survey, published on FRED",
                "Each adult is in one of three states every month",
                "Flows: thousands of people who moved from state i to state j in one month",
                f"{n['RDataFirst']} – {n['RDataLast']}",
                "  empty months are skipped, never filled with guesses",
                "Saved snapshot → the demo also works without internet",
            ],
            "states": ["Employed", "Unemployed (looking)", "Not in the labor force"],
            "kpis": [
                ("Households", "≈60,000", "interviewed per month"),
                ("Flow series", "9", "one per move i → j"),
                ("Empty months", n["RMonthsSkippedTotal"], "skipped (2025 shutdown)"),
            ],
            "formula": "P[i, j] = flow i → j ÷ all who started in i",
            "notes": f"""
Our data comes from the Bureau of Labor Statistics. Every month they interview about sixty thousand homes.
Because the same people are interviewed in consecutive months, BLS can count how many moved from one
state to another. These nine "flow" series are our raw material. We have data from {n['RDataFirst']} to
{n['RDataLast']}. Three months are empty, mainly because of the 2025 government shutdown, and we skip them.
To get probabilities, we divide each count by the total of its row.""",
        },
        "rv": {
            "title": "A random adult is a random variable",
            "takeaway": "The labor state of a random adult is a finite random variable with a PMF",
            "tag": "Topics 1–2",
            "pmf_caption": f"PMF from real data · {n['RPmfMonth']}",
            "bullets": [
                "X_t = labor state of a random adult in month t",
                "PMF from real data: values ≥ 0 that add up to 1",
                "Numbers built from X_t: indicator, income, duration",
            ],
            "notes": """
Topic 1: a random variable gives a value to each result of an experiment. Our experiment is "pick a random
adult"; the value is their labor state. Topic 2: the probability mass function lists the probability of each
value. From the real data, most adults are employed, a small share is unemployed, and about 38 percent are
not in the labor force. The probabilities are non-negative and add up to one.""",
        },
        "expectation": {
            "title": "Expectation, a fair game, and spread",
            "takeaway": "Unemployment insurance seen as a bet: the fair premium makes the expected gain zero",
            "tag": "Topics 3–4",
            "bullets": [
                "Income Y = g(X): E $5,000 · U $2,000 · N $0 (illustrative)",
                f"E[Y] = {n['RIncomeE']}, σ = {n['RIncomeSigma']}",
                f"3b: sample mean {n['RIncomeSample']} · Z = {n['RZIncome']}, p = {n['RZIncomeP']} → keep H₀",
                "3a: pay c per month, get B if you lose your job next month",
                "Bernoulli 1{X = U}: Var = p(1 − p)",
            ],
            "gain": "E[gain] = q·B − c = 0",
            "kpi_label": "Fair monthly premium c*",
            "kpi_caption": "the price that makes the bet fair",
            "kpis": [
                ("q = P(E→U)", n["RQJobLoss"], "job loss next month"),
                ("B", n["RPayout"], "expected benefits"),
                ("E[Y]", n["RIncomeE"], "monthly income"),
            ],
            "edge": "Charge more than c* → the insurer has a positive expected advantage, like a casino's "
                    "house edge.",
            "notes": f"""
Topic 3: the expectation is the long-run average. With our illustrative incomes, the expected monthly income
is {n['RIncomeE']}. 3b: when we simulate 100,000 adults, the sample mean is {n['RIncomeSample']}. Is that different from
the expectation? The Z test from class: H0 says mu equals E of Y; Z is {n['RZIncome']}, inside plus or minus
{n['RZCritTwo']}, p-value {n['RZIncomeP']}, so we do not reject H0 — the gap is sampling error. 3a: we see unemployment insurance as a bet. A worker loses the job next month with
probability {n['RQJobLoss']}. If the benefit is {n['RPayout']}, the fair premium is q times B, {n['RFairPremium']} per month.
Topic 4: the variance and the standard deviation measure the spread; the coefficient of variation of income
is {n['RIncomeCV']}.""",
        },
        "joint": {
            "title": "This month and next month are NOT independent",
            "takeaway": "This dependence is exactly the information a Markov chain uses",
            "tag": "Topics 5–6",
            "kpis": [
                ("χ² (n = 1,000)", n["RChiSq"], f"critical {n['RChiCritical']} (df {n['RChiDof']})"),
                ("Cramér's V", n["RCramersV"], "strong dependence"),
                ("Cell (U, U)", f"{n['RIndepGap']}×", "vs independence"),
            ],
            "bullets": [
                f"Bayes: of those in U, {n['RBayesE']} were E the month before",
                "Independent ⇔ joint = product of marginals",
            ],
            "cov_title": "Cov = 0 does not mean independent",
            "cov_text": "D ∈ {−1, 0, 1} and S = D²: Cov(D, S) = 0, but S depends completely on D.",
            "notes": f"""
Topic 5: the joint distribution of this month and next month comes from the flow table. Bayes' theorem reads it
backwards: of the people unemployed this month, {n['RBayesE']} were employed last month, {n['RBayesU']} were already
unemployed and {n['RBayesN']} were out of the labor force. Topic 6: if the two months were independent, the joint
table would equal the product of its marginals. It does not. The chance of being unemployed two months in a row
is about 13 times larger than independence predicts. The chi-square test in four steps: H0 is independence;
chi-square is {n['RChiSq']}; the critical value with {n['RChiDof']} degrees of freedom is {n['RChiCritical']}; we reject H0. And a warning: covariance zero does not mean independent. If D is -1, 0
or 1 and S is D squared, their covariance is zero, but S depends completely on D.""",
        },
        "jensen": {
            "title": "Function of a random variable: Jensen",
            "takeaway": "Never plug the average into a nonlinear function",
            "tag": "Topic 7",
            "g": "g(T) = $2,000 × min(T, cap)",
            "kpis": [
                ("E[g(T)]", n["RJensenEG"], "true expected cost"),
                ("g(E[T])", n["RJensenGE"], "average plugged in"),
                ("Too high by", n["RJensenGap"], "cap = 6 months"),
            ],
            "bullets": [
                "g bends (concave) ⇒ E[g(T)] ≤ g(E[T])",
                "Short caps: big gap · long caps: the cap almost never binds",
            ],
            "notes": f"""
Topic 7 is about functions of random variables. Unemployment benefits stop after a maximum number of months,
so the total benefit is 2,000 dollars times the minimum of the duration and the cap. This function bends, so
the average of g is smaller than g of the average. With a 6-month cap the true expected cost is {n['RJensenEG']},
but if we plug the average duration into g we get {n['RJensenGE']}. In the demo we move the cap with a slider.""",
        },
        "durations": {
            "title": "How long does unemployment last?",
            "takeaway": "Geometric in whole months, Exponential in continuous time — the same law, rounded up",
            "tag": "Topics 8–9",
            "kpis": [
                ("Exit p", n["RExitP"], "per month"),
                ("E[T] = 1/p", n["RETMonths"], "months"),
                ("λ", n["RExpRate"], "Exponential rate"),
            ],
            "bullets": [
                f"Discrete: T ~ Geometric(p) · Z test of 1/p: p = {n['RZDurationP']}",
                "Continuous: Exponential(λ), same P(T > k) at whole months",
            ],
            "real_title": f"Reality: {n['RUempmean']} weeks vs model {n['RETWeeks']}",
            "real_text": "The model has no memory; in reality, finding a job gets harder with time.",
            "notes": f"""
Topic 8: each month an unemployed person leaves unemployment with probability {n['RExitP']}. The number of months
is Geometric, with mean one over p, about {n['RETMonths']} months; the Z test does not reject this mean (p-value
{n['RZDurationP']}). With the Binomial law, out of {n['RLosersWorkers']} workers, the chance that {n['RLosersAtLeast']} or more lose
their job next month is {n['RLosersBinom']}; Poisson gives {n['RLosersPoisson']} and the Normal approximation
{n['RLosersNormal']}. Topic 9: if we measure time exactly, we get the
Exponential distribution, its continuous version; at whole months both give the same chance of still being
unemployed. But the real average is {n['RUempmean']} weeks, much longer: the Markov model has no memory, and in
reality the chance of finding a job falls the longer you wait.""",
        },
        "cdf": {
            "title": "The CDF: F(x) = P(X ≤ x)",
            "takeaway": "A staircase for discrete variables, a smooth curve for continuous ones — both go from 0 to 1",
            "tag": "Topic 10",
            "formulas": [
                ("F(x) = P(X ≤ x)", 16),
                ("F(k) = 1 − (1 − p)ᵏ", 16),
                (f"F(x) = 1 − e^(−λx), λ = {n['RExpRate']}", 13),
            ],
            "notes": """
Topic 10: the cumulative distribution function gives the probability of a value less than or equal to x. On
the left, monthly income is discrete, so its CDF is a staircase: it jumps at 0, 2,000 and 5,000 dollars by the
probability of each state. On the right, the unemployment duration: the Geometric CDF is a staircase, the
Exponential CDF is a smooth curve, and they touch at every whole month. The CDF of 20,000 simulated people
sits on top of the theory. Every CDF goes from 0 to 1 and never goes down.""",
        },
        "randomness": {
            "title": "How the computer makes randomness",
            "takeaway": "Same seed, same numbers: every result in this talk can be repeated exactly",
            "tag": "Topic 13",
            "kpis": [
                ("Generator", "PCG64", "NumPy, pseudo-random"),
                ("Seed", n["RSeed"], "fixed for every run"),
            ],
            "rule": "Inverse transform: draw u ~ U(0, 1), take the first\nstate whose cumulative probability is > u",
            "from_u": "From U, next month:",
            "example": f"Example: u = 0.62 falls in the U block → the person stays unemployed next month.",
            "notes": f"""
Topic 13: computers make pseudo-random numbers with a formula. We use the PCG64 generator with seed {n['RSeed']}.
Same seed, same numbers, so anyone can repeat our results — the notebook checks this. To simulate the next
month we use inverse transform sampling: from U, the cumulative probabilities split the line from 0 to 1 into
three blocks. We draw a uniform number u and see which block it falls in.""",
        },
        "lln": {
            "title": "Law of Large Numbers — and no 'compensation'",
            "takeaway": "Averages settle down by dilution, not because bad luck is paid back",
            "tag": "Topic 12",
            "share": f"One person, 200,000 months: share in U = {n['RLLNShare']} → π_U = {n['RPiUNormal']}",
            "streaks": f"After 1, 3 or 5 months in U, still {n['RStayA']}, {n['RStayC']}, {n['RStayE']} stay "
                       f"· Z test: all p ≥ {n['RStreakPMin']}",
            "notes": f"""
Topic 12: the Law of Large Numbers says the sample average gets close to the expected value. One simulated
person, followed for 200,000 months, spends almost exactly the stationary share of time unemployed. But the
law does NOT say that bad luck must be compensated soon — that is the gambler's fallacy. On the right: after
1, 3 or 5 months unemployed in a row, the chance to stay unemployed is the same: the Z test for a
proportion never rejects H0 that it equals P of U to U (all p-values at least {n['RStreakPMin']}). Old streaks are
not corrected; they are just diluted by many new months.""",
        },
        "clt": {
            "title": "Central Limit Theorem and Monte Carlo error",
            "takeaway": "Skewed for one person, Normal for many: the spread falls like σ/√n",
            "tag": "Topic 11",
            "kpis": [
                ("Spread, n = 1", n["RCLTStdA"], "one person"),
                ("n = 10", n["RCLTStdB"], "ten people"),
                ("n = 100", n["RCLTStdC"], "a hundred"),
            ],
            "mc": f"Monte Carlo error {n['RMCRmseFirst']} → {n['RMCRmseLast']} when n grows ×256 (√256 = 16)",
            "notes": f"""
Topic 11: the Central Limit Theorem. One person's share of months unemployed is very skewed: most people are
never unemployed in a year. But the average of many people looks Normal, and its spread falls like sigma over
the square root of n. Because it is Normal, the chi-square interval from class applies: the 95% interval for
sigma with n = 100 is {n['RCLTSigmaLow']} to {n['RCLTSigmaHigh']}, and it contains the theory value {n['RCLTSigmaTheory']}.
The standard error of a Binomial proportion controls our Monte Carlo error: to make the error 2 times smaller we need
4 times more simulated people. The log-log chart shows the measured error on top of the theory line.""",
        },
        "linear_algebra": {
            "title": "Linear algebra: vectors, matrices, products",
            "takeaway": "A distribution is a row vector, the rules are a stochastic matrix",
            "tag": "Topics 14–17",
            "bullets": [
                "Distribution = row vector π = [π_E, π_U, π_N]",
                "Rules = square 3 × 3 matrix P; P⁰ = I; Pᵗ = moves in t months",
                "Matrix product coded by hand with 3 loops",
                "Probability vector: πᵢ ≥ 0, Σ πᵢ = 1",
                "Stochastic matrix: every row is a probability vector",
            ],
            "table_header": ("P normal", "→ E", "→ U", "→ N"),
            "from": "from",
            "kpis": [
                ("Hand-made vs NumPy", n["RMatmulDiff"], "rounding only"),
                ("Row sums", "= 1", "checked with tolerance 1e-9"),
            ],
            "notes": f"""
Topics 14 to 17. We write the distribution as a row vector and the rules as a square matrix. Powers of P give
the probabilities of moving in t months, and P to the zero is the identity. We programmed matrix
multiplication by hand with three loops and compared it with NumPy: the difference is about {n['RMatmulDiff']},
just rounding. Every function checks that vectors are probability vectors and that matrices are stochastic —
non-negative, rows adding up to one — always with a small tolerance.""",
        },
        "transition": {
            "title": "Transition matrix P for each period",
            "takeaway": "Most people stay where they are; unemployment is short",
            "tag": "Topic 18",
            "mle": "Conditional probability: P(j | i) = nᵢⱼ / nᵢ",
            "notes": f"""
Topic 18: the transition matrix. We add up the monthly flows of each period and divide each row by its total.
Each entry is a conditional probability from the contingency table, the probability of j given i (it is also
the maximum likelihood estimate). In normal years, {n['RPNormalEE']} of employed people stay employed; only
{n['RPNormalUU']} of the unemployed stay unemployed — unemployment is short. During COVID, job loss went up; in the
recovery, job loss is the lowest of the three periods.""",
        },
        "learn": {
            "title": "LEARN: every start leads to the same π",
            "takeaway": "A regular chain forgets where it started; the model learned the normal rules",
            "tag": "Topics 19–20",
            "kpis": [
                ("Model long run", n["RModelRateNormal"], "unemployment rate"),
                ("Reality", n["RRealRateNormal"], "average 1990–2019"),
            ],
            "bullets": [
                f"Regular: P^k > 0 with k = {n['RRegularKNormal']} ⇒ one stationary π",
                "Solved 2 ways (eigenvector, linear system): same answer",
                f"|λ₂| = {n['RLambdaNormal']}: within 1% after {n['RMixNormal']} months",
            ],
            "notes": f"""
Topics 19 and 20. The distribution moves forward with pi of t equals pi of zero times P to the t. Our matrix is
regular, so there is exactly one stationary distribution, and every start converges to it: everyone
employed, everyone unemployed, or equal shares — all end at the same place. We solved pi P equals pi in two
ways and got the same answer. The second eigenvalue, {n['RLambdaNormal']}, sets the speed. The long-run unemployment rate
is {n['RModelRateNormal']}, and the real average was {n['RRealRateNormal']}. The model learned the normal rules.""",
        },
        "break": {
            "title": "BREAK: COVID changed the rules",
            "takeaway": "The model was not wrong about the old rules — the rules changed",
            "tag": "Topic 19",
            "kpis": [
                ("Forecast", n["RAprilForecast"], "April 2020"),
                ("Reality", n["RAprilActual"], "April 2020"),
                ("Peak P(E→U)", n["RPeakEU"], "monthly"),
            ],
            "homogeneity": "One P for every month (time-homogeneity) — COVID broke it",
            "notes": f"""
Now we BREAK the model. We start from the real situation in February 2020 and forecast with the normal rules.
The forecast for April 2020 is {n['RAprilForecast']}; reality was {n['RAprilActual']}. A right-tail Z test for a proportion,
with a survey of {n['RCovidN']} people, gives Z of about {n['RCovidZ']}, far above {n['RZCritRight']}: we reject the normal rules.
The model is not wrong about the old rules — the rules changed. On the right, the monthly probability of losing a job: flat for 30 years,
then a spike to {n['RPeakEU']} in April 2020. A Markov chain with one matrix assumes this line is flat.""",
        },
        "recover": {
            "title": "RECOVER: new rules after 2022",
            "takeaway": "A new period needs a new matrix — then the model works again",
            "tag": "Topic 20",
            "kpis": [
                ("Model long run", n["RModelRateRecovery"], "unemployment rate"),
                ("Reality", n["RRealRateRecovery"], "average 2022–2026"),
            ],
            "kpis_more": [
                ("P(E→U)", n["RPRecoveryEU"], "lowest of 3 periods"),
                ("Long-run share in N", n["RPiRecoveryN"], f"vs {n['RPiNormalN']} before 2020"),
            ],
            "lesson": "When the rules change, estimate a new matrix.",
            "notes": f"""
Finally the market RECOVERS. With the matrix of 2022 to today, the long-run unemployment rate is
{n['RModelRateRecovery']}, very close to the real {n['RRealRateRecovery']}. Job loss is now the lowest of the three periods.
The share of people not in the labor force is higher than before 2020, which fits an older population.
Lesson: when the rules change, we must estimate a new matrix.""",
        },
        "sensitivity": {
            "title": "Sensitivity and limitations",
            "takeaway": "Small changes in job loss move long-run unemployment a lot",
            "tag": "Limits",
            "kpis": [
                (f"P(E→U) {n['RSensLowFactor']}", n["RSensLow"], "long-run rate"),
                ("Base", n["RSensBase"], "long-run rate"),
                (f"P(E→U) {n['RSensHighFactor']}", n["RSensHigh"], "long-run rate"),
            ],
            "limits_title": "Limitations",
            "limits": [
                "No memory: real job finding falls with time",
                "One P per period: cannot see sudden shocks",
                "One chain for everybody (age, education differ)",
                "Survey errors create false moves (U ↔ N)",
                "Incomes and benefit cap are illustrative values",
            ],
            "notes": f"""
Sensitivity: if the probability of losing a job goes up by 20 percent, long-run unemployment goes from
{n['RSensBase']} to {n['RSensHigh']}. Small changes in job loss matter a lot. Limitations: the chain has no memory, one
matrix per period cannot see shocks, everybody shares one matrix, the survey has measurement errors, and
our income values are illustrative. These are the places where a better model would start.""",
        },
        "conclusions": {
            "title": "Conclusions and links to AI",
            "takeaway": "Simple, exact, testable — and honest about when it breaks",
            "tag": "Summary",
            "cards": [
                ("What works", [
                    "A 3 × 3 chain matches long-run unemployment in stable times",
                    "Regular P ⇒ unique π; speed = |λ₂|",
                    "Simulation confirms every matrix result",
                ]),
                ("Where it breaks", [
                    "Shocks break time-homogeneity",
                    "No memory: spells are too short",
                    "Fix: new rules per period, duration states",
                ]),
                ("Links to AI", [
                    "Hidden Markov and n-gram models",
                    "Distribution shift (COVID)",
                    "PageRank, MCMC, mixing time",
                    "Reinforcement learning (MDPs)",
                ]),
            ],
            "message": "A model trained on the past is only as good as the rules it learned.",
            "notes": """
To conclude: a simple three-state Markov chain describes the job market very well in stable times, and linear
algebra tells us why and how fast it converges. Our simulations confirm the theory. The model breaks when the
rules change, which in AI we call distribution shift. The same tools appear in hidden Markov models,
language models, PageRank, MCMC, reinforcement learning and credit risk.""",
        },
        "demo": {
            "title": "Live demo",
            "takeaway": "Every chart and number in these slides was produced by the same program",
            "tag": "Demo",
            "open": "Open in Google Colab → Runtime → Run all",
            "kpis": [
                ("Checks", n["RChecksPassed"], "reproducible checks"),
                ("Tests", "213", "automatic (pytest)"),
                ("Widgets", "5", "period, month, start, n, seed"),
            ],
            "repo_label": "Code and data",
            "repo_caption": "open source",
            "thanks": "Thank you — questions?",
            "notes": """
Now we switch to the live demo in Google Colab. We will show: the PMF slider, the fair premium game, the
benefit cap for Jensen, the LLN and CLT simulations, and the forecast that breaks in April 2020.
Every chart and number in these slides was produced by this same program.""",
        },
    }
