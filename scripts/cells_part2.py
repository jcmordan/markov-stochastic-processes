"""Notebook cells, part 2: Parts III-V (Topics 11-20), checks, summary, references."""

PART3_MD = r"""
# Part III – Asymptotics and computational randomness
"""

T13_MD = r"""
<a id="t13"></a>
## [Topic 13] Principles and techniques of randomness
- **Generator:** NumPy's **PCG64** (the same one `np.random.default_rng` uses), a pseudo-random generator: numbers *look* random but come from a formula.
- **Seed:** the starting number. **Same seed → same numbers → same results** (reproducible). We use `SEED = 8515` everywhere.
- **Inverse transform sampling:** draw u ~ Uniform(0, 1); the next state is the first one whose **cumulative** probability is > u.
"""

T13_CODE = r"""
row_e = P_NORMAL[E]
cum_e = np.cumsum(row_e)
print("From E, probabilities:", np.round(row_e, 4), " cumulative:", np.round(cum_e, 4))
u = sim.make_rng(SEED).random(6)
picked = sim.inverse_transform(u, np.repeat(P_NORMAL[[E]], len(u), axis=0))
display(pd.DataFrame({"u ~ Uniform(0,1)": u.round(4), "next state": [STATES[i] for i in picked]}))

run_1 = sim.simulate_paths(P_NORMAL, PI_REAL, 1_000, 12, sim.make_rng(SEED))
run_2 = sim.simulate_paths(P_NORMAL, PI_REAL, 1_000, 12, sim.make_rng(SEED))
run_3 = sim.simulate_paths(P_NORMAL, PI_REAL, 1_000, 12, sim.make_rng(SEED + 1))
print(f"Same seed -> identical results: {np.array_equal(run_1, run_2)}   Different seed -> identical: {np.array_equal(run_1, run_3)}")
record(seed=SEED, generator="PCG64", reproducible=bool(np.array_equal(run_1, run_2)))


def one_person(seed: int) -> None:
    path = sim.simulate_paths(P_NORMAL, PI_REAL, 1, 24, sim.make_rng(seed))[0]
    print(f"seed {seed}: " + " ".join(STATES[s] for s in path))


widgets.interact(one_person, seed=widgets.IntText(SEED, description="Seed"));
"""

T12_MD = r"""
<a id="t12"></a>
## [Topic 12] Law of Large Numbers (LLN) ★
Follow one person for many months. The **share of months in U** gets closer to π_U as months grow.

**What the LLN does NOT say:** that a bad streak must be "paid back" soon (gambler's fallacy). After 1, 3 or 5 months
unemployed in a row, the chance to stay unemployed is still P(U→U). Old streaks are not compensated; they are just
**diluted** by many new months.

**Class method — Z test for a proportion:** after a streak of k months, H0: P(stay in U) = P(U→U).
Z = (p̂ − p₀)/√(p₀(1 − p₀)/n), reject if |Z| > 1.96. Not rejecting means: no "compensation".
"""

T12_CODE = r"""
PI_U = PI_NORMAL[U]
LONG = sim.simulate_paths(P_NORMAL, PI_NORMAL, 1, 200_000, sim.make_rng(SEED))[0]
save(plots.plot_running_average((LONG == U).astype(float), PI_U, "LLN: share of months unemployed -> π_U",
                                "Share of months in U", target_label="π_U"), "fig12_lln")
STREAKS = [1, 2, 3, 4, 5]
streak_results = [sim.stay_probability_after_streak(LONG, U, k) for k in STREAKS]
stay = [share for share, _ in streak_results]
show_and_save(plots.plot_streaks(STREAKS, stay, P_NORMAL[U, U], "No compensation after a streak"), "fig12_no_compensation")
streak_tests = {k: inf.z_test_proportion(share, P_NORMAL[U, U], cases) for k, (share, cases) in zip(STREAKS, streak_results)}
display(pd.DataFrame([{"streak (months)": k, "cases n": cases, "stay share": share, "Z": streak_tests[k].statistic,
                       "p-value": streak_tests[k].p_value, "decision": "reject" if streak_tests[k].reject else "do not reject"}
                      for k, (share, cases) in zip(STREAKS, streak_results)]).round(4))
record(lln_final_share=float((LONG == U).mean()), pi_u_normal=PI_U, stay_after_streak=dict(zip(map(str, STREAKS), stay)),
       streak_z_tests={str(k): {"cases": cases, "z": streak_tests[k].statistic, "p_value": streak_tests[k].p_value,
                                "reject": streak_tests[k].reject} for k, (_, cases) in zip(STREAKS, streak_results)})


def lln_demo(months: int, seed: int) -> None:
    path = sim.simulate_paths(P_NORMAL, PI_NORMAL, 1, months, sim.make_rng(seed))[0]
    share = (path == U).mean()
    print(f"{months:,} months: share in U = {share:.4f}   pi_U = {PI_U:.4f}   error = {share - PI_U:+.4f}")
    show(plots.plot_running_average((path == U).astype(float), PI_U, "LLN: share of months unemployed -> π_U",
                                    "Share of months in U", target_label="π_U"))


widgets.interact(lln_demo,
                 months=widgets.SelectionSlider(options=[100, 1_000, 10_000, 100_000], value=10_000, description="Months"),
                 seed=widgets.IntText(SEED, description="Seed"));
"""

T11_MD = r"""
<a id="t11"></a>
## [Topic 11] Central Limit Theorem (CLT) ★
Simulate **n people for 12 months**; for each group compute the average share of months unemployed. Repeat 1,000 times.
One person: very skewed (most are never unemployed). As n grows, the averages look **Normal** and their spread falls like **σ/√n**.

**Class methods:** the CLT is the reason the class formula **Z = (X̄ − μ)/(σ/√n)** works. And because the group averages are
Normal, we can use the **χ² confidence interval for σ**: (n−1)s²/χ²_R < σ² < (n−1)s²/χ²_L, and check that the theory value
σ₁/√100 falls inside.
"""

T11_CODE = r"""
CLT_REPEATS = 1_000
clt_rng = sim.make_rng(SEED)
CLT = {n: sim.clt_sample_means(P_NORMAL, PI_NORMAL, n, 12, CLT_REPEATS, clt_rng) for n in (1, 10, 100)}
show_and_save(plots.plot_clt(CLT, PI_U, "CLT: averages of n people become Normal"), "fig11_clt")
record(clt={str(n): {"mean": m.mean(), "std": m.std()} for n, m in CLT.items()})

S_100 = inf.sample_variance(CLT[100]) ** 0.5
SIGMA_THEORY_100 = inf.sample_variance(CLT[1]) ** 0.5 / 100 ** 0.5
clt_ci = inf.variance_confidence_interval(S_100, CLT_REPEATS, confidence=0.95)
print(f"n = 100: s = {S_100:.5f}, chi2_L = {clt_ci.chi_left:.1f}, chi2_R = {clt_ci.chi_right:.1f} ({clt_ci.dof} degrees of freedom)")
print(f"95% interval for sigma: {clt_ci.sd_low:.5f} < sigma < {clt_ci.sd_high:.5f}   theory sigma_1/sqrt(100) = {SIGMA_THEORY_100:.5f}"
      f" -> {'inside' if clt_ci.contains_sd(SIGMA_THEORY_100) else 'outside'}")
record(clt_sigma_interval={"s": S_100, "low": clt_ci.sd_low, "high": clt_ci.sd_high, "theory": SIGMA_THEORY_100,
                           "chi_left": clt_ci.chi_left, "chi_right": clt_ci.chi_right, "dof": clt_ci.dof,
                           "contains_theory": clt_ci.contains_sd(SIGMA_THEORY_100)})


def clt_demo(n_people: int) -> None:
    means = sim.clt_sample_means(P_NORMAL, PI_NORMAL, n_people, 12, CLT_REPEATS, sim.make_rng(SEED))
    print(f"n = {n_people}: mean of averages = {means.mean():.4f} (pi_U = {PI_U:.4f}), "
          f"spread = {means.std():.4f}, spread x sqrt(n) = {means.std() * n_people ** 0.5:.4f} (about constant)")
    show(plots.plot_clt({n_people: means}, PI_U, "CLT"))


widgets.interact(clt_demo, n_people=widgets.SelectionSlider(options=[1, 5, 10, 50, 100, 500], value=50, description="n people"));
"""

MC_MD = r"""
<a id="mc"></a>
## Monte Carlo convergence
Estimate the share unemployed after 12 months with **n simulated people**, 200 times. The error (RMSE) against the exact
matrix answer π(0)P¹² falls like **1/√n**: 4× more people → 2× smaller error.
The theory line is the class's standard error of a **Binomial proportion**, √(p q / n).
"""

MC_CODE = r"""
mc_table = sim.monte_carlo_error(P_NORMAL, PI_REAL, run_sizes=[100, 400, 1_600, 6_400, 25_600], months=12,
                                 repeats=200, rng=sim.make_rng(SEED))
display(mc_table.round(5))
exports.save_table(mc_table, "tab_mc_error", digits=5)
show_and_save(plots.plot_mc_error(mc_table, "Monte Carlo error falls like 1/√n"), "fig_mc_error")
record(monte_carlo=mc_table.to_dict("records"))
"""

PART4_MD = r"""
# Part IV – Linear algebra for stochastic processes
"""

T14_MD = r"""
<a id="t14"></a>
## [Topic 14] Vectors and matrices
The distribution is a **row vector** π = [π_E, π_U, π_N]. The dynamics is a **matrix** P (rows = from, columns = to).
"""

T14_CODE = r"""
print("pi (row vector, latest real month):", np.round(PI_REAL, 4), " shape:", PI_REAL.shape)
pd.DataFrame(P_NORMAL, index=[f"from {s}" for s in STATES], columns=[f"to {s}" for s in STATES]).round(4)
"""

T15_MD = r"""
<a id="t15"></a>
## [Topic 15] Square matrices: identity, powers, eigenvalues
P is 3×3. **P⁰ = I** (identity). **Pᵗ[i, j]** = probability of going from i to j in t months. **Move t**: all rows become equal (= π).
"""

T15_CODE = r"""
print("Square:", linalg.is_square(P_NORMAL), "  P^0 = I:", np.allclose(linalg.matrix_power(P_NORMAL, 0), np.eye(3)))
EIGEN = linalg.eigenvalues_sorted(P_NORMAL)
print("Eigenvalues (largest first):", np.round(EIGEN, 4))
record(eigenvalues_normal=EIGEN)


def power_demo(t: int) -> None:
    display(pd.DataFrame(linalg.matrix_power(P_NORMAL, t), index=[f"from {s}" for s in STATES],
                         columns=[f"to {s}" for s in STATES]).round(4))


widgets.interact(power_demo, t=widgets.IntSlider(1, 0, 120, description="Power t"));
"""

T16_MD = r"""
<a id="t16"></a>
## [Topic 16] Matrix multiplication
**C[i, j] = Σₖ A[i, k] · B[k, j]**. We wrote it by hand with 3 loops (`linalg.matmul_manual`) and compare with NumPy's `@`.
"""

T16_CODE = r"""
start = time.perf_counter()
manual = linalg.matmul_manual(P_NORMAL, P_NORMAL)
t_manual = time.perf_counter() - start
start = time.perf_counter()
fast = P_NORMAL @ P_NORMAL
t_numpy = time.perf_counter() - start
print(f"P x P: largest difference manual vs numpy = {np.abs(manual - fast).max():.1e}")
print(f"pi x P: largest difference = {np.abs(linalg.vecmat_manual(PI_REAL, P_NORMAL) - PI_REAL @ P_NORMAL).max():.1e}")
print(f"Time: manual {t_manual * 1e6:.0f} µs vs numpy {t_numpy * 1e6:.0f} µs (same answer; numpy is faster)")
record(matmul_max_difference=float(np.abs(manual - fast).max()))
"""

T17_MD = r"""
<a id="t17"></a>
## [Topic 17] Probability vectors and stochastic matrices
A probability vector has entries ≥ 0 that add up to 1. A **stochastic matrix** is square and every row is a probability vector.
Computers round decimals, so we check sums with a **tolerance** (1e-9), never with `==`. Every function in our code uses these validators.
"""

T17_CODE = r"""
print("pi is a probability vector:", linalg.is_probability_vector(PI_REAL))
print("P_normal is stochastic:", linalg.is_stochastic_matrix(P_NORMAL), "  row sums:", P_NORMAL.sum(axis=1))
for bad in ([0.5, 0.6, 0.0], [1.2, -0.2, 0.0]):
    try:
        linalg.validate_probability_vector(bad, name=str(bad))
    except ValueError as error:
        print("Rejected:", error)
"""

PART5_MD = r"""
# Part V – Markov chains: learn → break → recover
"""

T18_MD = r"""
<a id="t18"></a>
## [Topic 18] Transition matrix ★
**P[i, j] = (people who moved i → j) / (all people who started in i)**, summing the monthly flows of each period.
This is the **maximum likelihood estimate**. We build three: Normal (1990–2019), COVID (2020–2021), Recovery (2022–latest).
In the language of the class, each row is a **conditional probability** from the contingency table of flows:
P(next = j | now = i) = P(now = i ∩ next = j) / P(now = i).
"""

T18_CODE = r"""
show_and_save(plots.plot_matrices({m.period.label: m.P for m in MODELS.values()}, "Transition matrix P by period"),
              "fig18_transition_matrices")
for key, m in MODELS.items():
    table = pd.DataFrame(m.P, columns=[f"to {s}" for s in STATES])
    table.insert(0, "from", list(STATES))
    exports.save_table(table, f"tab18_p_{key}")
record(P={key: m.P for key, m in MODELS.items()})
change = pd.DataFrame((MODELS["covid"].P - P_NORMAL) * 100, index=[f"from {s}" for s in STATES], columns=[f"to {s}" for s in STATES])
display(Markdown("**COVID minus Normal** (percentage points):"))
display(change.round(2))
"""

T19_MD = r"""
<a id="t19"></a>
## [Topic 19] State distribution ★
**π(t) = π(0) · Pᵗ.** Pick a period, a start and a number of months.

**Break:** start from the real distribution of **February 2020** and forecast with P_normal. In April 2020 reality jumped
to ~15% unemployment; the model, which assumes **the same rules every month (time-homogeneity)**, could not see it.

**Class method — Z test for a proportion (right tail):** if the normal rules still held, the April 2020 rate would be the
forecast p₀. With a survey of about n = 60,000 people (conservative: one per interviewed household),
H0: p ≤ p₀, Ha: p > p₀, Z = (p̂ − p₀)/√(p₀q₀/n).
"""

T19_CODE = r"""
STARTS = {
    f"Real ({LATEST:%b %Y})": PI_REAL,
    "Real (Feb 2020)": data.stock_distribution_at(df, "2020-02-01"),
    "Everyone employed": np.array([1.0, 0.0, 0.0]),
    "Everyone unemployed": np.array([0.0, 1.0, 0.0]),
    "Equal shares": np.full(3, 1 / 3),
}
save(plots.plot_distribution_path(markov.distribution_path(STARTS["Everyone unemployed"], P_NORMAL, 60), PI_NORMAL,
                                  "π(t) from everyone unemployed (P_normal)"), "fig19_distribution_path")


def path_demo(period: str, start: str, months: int) -> None:
    model = MODELS[period]
    path = markov.distribution_path(STARTS[start], model.P, months)
    print(f"pi({months}) = {np.round(path[-1], 4)}   unemployment rate = {markov.unemployment_rate(path[-1]):.2%}")
    show(plots.plot_distribution_path(path, model.stationary, f"π(t), {model.period.label}, start: {start}"))


widgets.interact(path_demo,
                 period=widgets.Dropdown(options=[(m.period.label, k) for k, m in MODELS.items()], value="normal", description="Period"),
                 start=widgets.Dropdown(options=list(STARTS), value="Everyone unemployed", description="Start", style=WIDE),
                 months=widgets.IntSlider(24, 1, 120, description="Months t", continuous_update=False));
"""

T19B_CODE = r"""
COVID_FORECAST = markov.forecast_vs_actual(df, P_NORMAL, "2020-02-01", "2021-12-01")
show_and_save(plots.plot_forecast_vs_actual(COVID_FORECAST, "COVID broke the rules: forecast vs reality"), "fig19_covid_forecast")
april = COVID_FORECAST.loc["2020-04-01"]
print(f"April 2020: forecast {april.predicted_rate:.1%} vs real {april.actual_rate:.1%}")
record(covid_april_2020={"forecast": april.predicted_rate, "actual": april.actual_rate})
SURVEY_N = 60_000
z_april = inf.z_test_proportion(april.actual_rate, april.predicted_rate, SURVEY_N, tail="right")
four_steps(f"p <= {april.predicted_rate:.4f} (normal rules)", f"p > {april.predicted_rate:.4f}", z_april)
record(covid_z_test={"n": SURVEY_N, "z": z_april.statistic, "critical": z_april.critical, "p_value": z_april.p_value,
                     "reject": z_april.reject})

long_run = pd.DataFrame([{
    "period": m.period.label,
    "model long-run rate %": 100 * markov.unemployment_rate(m.stationary),
    "real average UNRATE %": data.period_slice(df, m.period)[data.UNEMPLOYMENT_RATE_SERIES].mean()} for m in MODELS.values()])
long_run["difference (pp)"] = long_run["model long-run rate %"] - long_run["real average UNRATE %"]
display(long_run.round(2))
exports.save_table(long_run, "tab19_long_run_vs_real", digits=2)
record(long_run_vs_real=long_run.to_dict("records"))
"""

T20_MD = r"""
<a id="t20"></a>
## [Topic 20] Regular chains and the stationary distribution ★
- **Regular:** some power Pᵏ has all entries > 0. Then there is **one** stationary π with **πP = π**, and **every** start converges to it.
- We solve πP = π **two ways**: left eigenvector for eigenvalue 1, and a linear system with Σπ = 1.
- **Speed:** the distance to π shrinks like **|λ₂|ᵗ** (second-largest eigenvalue).
"""

T20_CODE = r"""
rows = []
for key, m in MODELS.items():
    regular, k = markov.regularity(m.P)
    by_eig, by_solve = markov.stationary_by_eigenvector(m.P), markov.stationary_by_linear_system(m.P)
    rows.append({"period": m.period.label, "regular": regular, "k": k,
                 **{f"pi_{s}": by_eig[i] for i, s in enumerate(STATES)},
                 "methods differ by": np.abs(by_eig - by_solve).max(),
                 "|lambda_2|": markov.second_eigenvalue_modulus(m.P),
                 "months to 1%": markov.mixing_time(m.P, 0.01)})
stationary_table = pd.DataFrame(rows)
display(stationary_table.round(4))
exports.save_table(stationary_table, "tab20_stationary")
record(stationary=stationary_table.to_dict("records"))

starts = {name: markov.distribution_path(STARTS[name], P_NORMAL, 60)
          for name in ("Everyone employed", "Everyone unemployed", "Equal shares")}
show_and_save(plots.plot_convergence_from_starts(starts, PI_U, "3 different starts, 1 stationary π"), "fig20_convergence_starts")
show_and_save(plots.plot_distance_decay(markov.distance_to_stationary(STARTS["Everyone unemployed"], P_NORMAL, 80),
                                        markov.second_eigenvalue_modulus(P_NORMAL), "Speed of convergence"),
              "fig20_distance_decay")
show_and_save(plots.plot_period_comparison({k: m.stationary for k, m in MODELS.items()},
                                           {k: m.period.label for k, m in MODELS.items()},
                                           "Long-run distribution π by period"), "fig20_stationary_by_period")
"""

HOMOG_MD = r"""
<a id="homog"></a>
## Are the rules the same every month? (time-homogeneity)
We estimate one **P_t per month**. A Markov model with one P assumes this line is flat. It is not: 2008–2009 and,
much more, April 2020 broke the pattern.
"""

HOMOG_CODE = r"""
MONTHS_P, P_MONTHLY = markov.monthly_transition_matrices(df)
spans = {k: (p.start, p.end or MONTHS_P[-1]) for k, p in data.PERIODS.items()}
show_and_save(plots.plot_monthly_probability(MONTHS_P, P_MONTHLY[:, E, U], spans, "Monthly probability of losing a job, P(E → U)",
                                             "P(E → U)"), "fig_monthly_e_to_u")
peak = int(np.argmax(P_MONTHLY[:, E, U]))
print(f"Peak: {MONTHS_P[peak]:%B %Y}, P(E->U) = {P_MONTHLY[peak, E, U]:.2%} vs normal-years {P_NORMAL[E, U]:.2%}")
record(monthly_e_to_u_peak={"month": MONTHS_P[peak], "value": P_MONTHLY[peak, E, U]})
"""

SENS_MD = r"""
<a id="sens"></a>
## Sensitivity analysis
Change P(E→U) by ±10–20% (the change is taken from P(E→E), so the row still adds up to 1) and see how the long-run
unemployment rate moves.
"""

SENS_CODE = r"""
FACTORS = [0.8, 0.9, 1.0, 1.1, 1.2]
sens = markov.sensitivity_table(P_NORMAL, "E", "U", FACTORS)
display(sens.round(4))
exports.save_table(sens, "tab_sensitivity")
show_and_save(plots.plot_sensitivity(sens, "Sensitivity of long-run unemployment"), "fig_sensitivity")
record(sensitivity=sens.to_dict("records"))


def sensitivity_demo(change_percent: int) -> None:
    row = markov.sensitivity_table(P_NORMAL, "E", "U", [1 + change_percent / 100]).iloc[0]
    print(f"P(E->U) {change_percent:+d}% = {row.probability:.4f}  ->  long-run unemployment rate {row.unemployment_rate:.2%} "
          f"(base {markov.unemployment_rate(PI_NORMAL):.2%})")


widgets.interact(sensitivity_demo, change_percent=widgets.IntSlider(10, -30, 30, 5, description="Change (%)"));
"""

CHECKS_MD = r"""
<a id="checks"></a>
## Reproducible checks
Automatic checks of the main properties (the full test suite is in `tests/`, run with `pytest`).
"""

CHECKS_CODE = r"""
checks = {
    "every P is a stochastic matrix": all(linalg.is_stochastic_matrix(m.P) for m in MODELS.values()),
    "every pi is a probability vector": all(linalg.is_probability_vector(m.stationary) for m in MODELS.values()),
    "pi P = pi (stationary)": all(np.allclose(m.stationary @ m.P, m.stationary, atol=1e-12) for m in MODELS.values()),
    "two stationary methods agree": all(np.allclose(markov.stationary_by_eigenvector(m.P), markov.stationary_by_linear_system(m.P)) for m in MODELS.values()),
    "manual matmul = numpy @": np.allclose(linalg.matmul_manual(P_NORMAL, P_NORMAL), P_NORMAL @ P_NORMAL),
    "every chain is regular": all(markov.regularity(m.P)[0] for m in MODELS.values()),
    "same seed -> same simulation": np.array_equal(run_1, run_2),
    "LLN: long-run share close to pi_U": abs((LONG == U).mean() - PI_U) < 0.005,
    "simulated duration close to 1/p": abs(DURATIONS.mean() - ET_MONTHS) / ET_MONTHS < 0.03,
    "normal-years model within 0.5 pp of reality": abs(long_run.loc[0, "difference (pp)"]) < 0.5,
}
for name, ok in checks.items():
    print(("PASS  " if ok else "FAIL  ") + name)
assert all(checks.values()), "Some checks failed."
record(checks={name: bool(ok) for name, ok in checks.items()})
"""

SUMMARY_MD = r"""
<a id="summary"></a>
## Summary ★
"""

SUMMARY_CODE = r"""
normal_rate = markov.unemployment_rate(PI_NORMAL)
recovery_rate = markov.unemployment_rate(MODELS["recovery"].stationary)
summary = pd.DataFrame([
    ("Learn", "Long-run unemployment, model (1990-2019)", f"{normal_rate:.2%}"),
    ("Learn", "Real average UNRATE (1990-2019)", f"{long_run.loc[0, 'real average UNRATE %']:.2f}%"),
    ("Break", "April 2020 forecast with P_normal", f"{april.predicted_rate:.1%}"),
    ("Break", "April 2020 real unemployment rate", f"{april.actual_rate:.1%}"),
    ("Break", "Peak monthly P(E→U)", f"{P_MONTHLY[peak, E, U]:.2%} ({MONTHS_P[peak]:%b %Y})"),
    ("Recover", "Long-run unemployment, model (2022-latest)", f"{recovery_rate:.2%}"),
    ("Recover", "Real average UNRATE (2022-latest)", f"{long_run.loc[2, 'real average UNRATE %']:.2f}%"),
    ("Theory", "Convergence speed |λ₂| (normal)", f"{markov.second_eigenvalue_modulus(P_NORMAL):.3f}"),
    ("Theory", "Months to get within 1% of π", f"{markov.mixing_time(P_NORMAL, 0.01)}"),
    ("Theory", "Expected unemployment spell E[T]", f"{ET_MONTHS:.2f} months"),
    ("Theory", "Fair insurance premium c*", f"${FAIR:,.2f}/month"),
], columns=["story", "quantity", "value"])
display(summary)
exports.save_table(summary, "tab_summary")
display(Markdown(f'''
- **Learn:** with the rules of 1990–2019, the chain predicts a long-run unemployment rate of **{normal_rate:.2%}**; reality averaged **{long_run.loc[0, "real average UNRATE %"]:.2f}%**.
- **Break:** COVID changed the rules. The old P predicted **{april.predicted_rate:.1%}** for April 2020; reality was **{april.actual_rate:.1%}**. One fixed P (time-homogeneity) cannot see shocks.
- **Recover:** with the rules of 2022–today, the long-run rate is **{recovery_rate:.2%}** (real average **{long_run.loc[2, "real average UNRATE %"]:.2f}%**).
- **Theory meets data:** the chain is regular, every start converges to the same π (in about {markov.mixing_time(P_NORMAL, 0.01)} months), and simulation agrees with the matrix results (LLN, CLT, error ~ 1/√n).
'''))
record(summary=summary.to_dict("records"))
print("All outputs saved in outputs/ (figures, tables, results.json).")
"""

REFS_MD = r"""
<a id="refs"></a>
## References
**Data**
- U.S. Bureau of Labor Statistics. *Current Population Survey: Labor Force Status Flows.* https://www.bls.gov/cps/cps_flows.htm
- Federal Reserve Bank of St. Louis. *FRED, Federal Reserve Economic Data* (series LNS17000000–LNS18000000, CE16OV, UNEMPLOY, LNS15000000, UNRATE, UEMPMEAN). https://fred.stlouisfed.org

**Books**
- Ross, S. M. (2019). *Introduction to Probability Models* (12th ed.). Academic Press.
- Grinstead, C. M., & Snell, J. L. (1997). *Introduction to Probability* (2nd ed.). American Mathematical Society.
- Norris, J. R. (1997). *Markov Chains*. Cambridge University Press.
- Levin, D. A., Peres, Y., & Wilmer, E. L. (2017). *Markov Chains and Mixing Times* (2nd ed.). American Mathematical Society.
- Strang, G. (2016). *Introduction to Linear Algebra* (5th ed.). Wellesley-Cambridge Press.
- Lipschutz, S., & Lipson, M. (2000). *Schaum's Outline of Probability* (2nd ed.). McGraw-Hill.

**Articles**
- Abowd, J. M., & Zellner, A. (1985). Estimating gross labor-force flows. *Journal of Business & Economic Statistics, 3*(3), 254–283.
- Frazis, H. J., Robison, E. L., Evans, T. D., & Duff, M. A. (2005). Estimating gross flows consistent with stocks in the CPS. *Monthly Labor Review, 128*(9), 3–9.
- Fujita, S., & Ramey, G. (2009). The cyclicality of separation and job finding rates. *International Economic Review, 50*(2), 415–430.
- Shimer, R. (2012). Reassessing the ins and outs of unemployment. *Review of Economic Dynamics, 15*(2), 127–148.
- Elsby, M. W. L., Hobijn, B., & Şahin, A. (2015). On the importance of the participation margin for labor market fluctuations. *Journal of Monetary Economics, 72*, 64–82.
- O'Neill, M. E. (2014). *PCG: A family of simple fast space-efficient statistically good algorithms for random number generation* (Tech. Rep. HMC-CS-2014-0905). Harvey Mudd College.

**Course**
- Estrella, R. D. (2026). *Introducción a las Distribuciones de Probabilidades para Ciencias de Datos e Inteligencia Artificial* (course material, UASD).
"""

CELLS_PART2 = [
    ("md", PART3_MD), ("md", T13_MD), ("code", T13_CODE), ("md", T12_MD), ("code", T12_CODE),
    ("md", T11_MD), ("code", T11_CODE), ("md", MC_MD), ("code", MC_CODE),
    ("md", PART4_MD), ("md", T14_MD), ("code", T14_CODE), ("md", T15_MD), ("code", T15_CODE),
    ("md", T16_MD), ("code", T16_CODE), ("md", T17_MD), ("code", T17_CODE),
    ("md", PART5_MD), ("md", T18_MD), ("code", T18_CODE), ("md", T19_MD), ("code", T19_CODE), ("code", T19B_CODE),
    ("md", T20_MD), ("code", T20_CODE), ("md", HOMOG_MD), ("code", HOMOG_CODE), ("md", SENS_MD), ("code", SENS_CODE),
    ("md", CHECKS_MD), ("code", CHECKS_CODE),
]
# The web app section goes between the checks and the summary (see notebook_cells.py).
CELLS_PART2_END = [("md", SUMMARY_MD), ("code", SUMMARY_CODE), ("md", REFS_MD)]
