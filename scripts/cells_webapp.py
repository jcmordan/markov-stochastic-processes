"""Notebook cells: the probability web app (after "Reproducible checks", before "Summary")."""

WEBAPP_MD = r"""
<a id="webapp"></a>
## Probability web app ★
The same calculator as a simple web page for people who do not read formulas: ask a question about jobs, get the chance in **one sentence**.
The math is hidden under "Show the math". Nothing here is saved to the paper or the slides.

It answers two job-market questions from the Markov chain: **"Where will a worker be in N months?"** (pick today's status, the months and the rules: normal years or the COVID shock) and **"What does the job market look like in the long run?"** (the unemployment rate it settles at). The other two questions are the ones from the calculator above.

- **Cell 1** builds the page (it needs the `gradio` package; Colab installs it for you).
- **Cell 2** checks the two new Markov answers against Topics 15 and 20 (no `gradio` needed).
- **Cell 3** opens the page. In Colab it also makes a **share link**: anyone with the link can use it while this notebook runs.
- Offline or headless, cell 3 only prints a short note, and the calculator above still works.
"""

BUILD_CODE = r"""
from markov_labor import calculator_web

WEB_DEFAULTS = calculator_web.AppDefaults(
    workers=WORKERS, job_loss_pct=Q_JOB_LOSS * 100, at_least=AT_LEAST, exit_pct=P_EXIT * 100,
    markov=calculator_web.MarkovDefaults({"normal": P_NORMAL, "covid": MODELS["covid"].P}))
web_demo = calculator_web.build_or_explain(WEB_DEFAULTS, IN_COLAB)
"""

MARKOV_CHECK_CODE = r"""
# Check: the web app's two Markov answers match Topic 15 (P^n) and Topic 20 (long-run shares). Runs headless.
from markov_labor import PROB_TOL, STATES, linalg, markov, markov_app


def report(label: str, passed: bool, detail: str) -> None:
    print(f"{'PASS' if passed else 'FAIL'}: {label}: {detail}")
    assert passed, label


def check_markov_answers() -> None:
    for period, P in {"normal": P_NORMAL, "covid": MODELS["covid"].P}.items():
        for months in (6, 120):
            powers = linalg.matrix_power(P, months)
            rows = {s: markov_app.status_chances(s, months, P) for s in STATES}
            worst = max(abs(rows[s] - powers[i]).max() for i, s in enumerate(STATES))
            report(f"N-month rows = matrix_power rows for E, U, N ({period}, n = {months})",
                   worst <= PROB_TOL, f"largest difference {worst:.2e}")
            sum_gap = max(abs(row.sum() - 1) for row in rows.values())
            report(f"row sums = 1 ({period}, n = {months})", sum_gap <= PROB_TOL, f"largest gap {sum_gap:.2e}")
    for period, stored in (("normal", PI_NORMAL), ("covid", MODELS["covid"].stationary)):
        shares = markov_app.long_run_shares(P_NORMAL if period == "normal" else MODELS["covid"].P)
        gap = abs(shares - stored).max()
        name = "PI_NORMAL" if period == "normal" else 'MODELS["covid"].stationary'
        report(f"long-run shares = {name} ({period})", gap <= PROB_TOL, f"largest difference {gap:.2e}")
    rate = markov.unemployment_rate(markov_app.long_run_shares(P_NORMAL))
    expected = markov.unemployment_rate(PI_NORMAL)
    report("long-run rate = markov.unemployment_rate(PI_NORMAL)", abs(rate - expected) <= PROB_TOL,
           f"web app {rate:.6f}, topic {expected:.6f}")


check_markov_answers()
"""

LAUNCH_MD = r"""
**Open the page.** In Colab this makes a public link; anyone with the link can use it while this notebook runs.
It only does calculations (no files, no saving).
"""

LAUNCH_CODE = r"""
calculator_web.launch_app(web_demo, IN_COLAB, os.environ)
"""

CELLS_WEBAPP = [("md", WEBAPP_MD), ("code", BUILD_CODE), ("code", MARKOV_CHECK_CODE), ("md", LAUNCH_MD),
                ("code", LAUNCH_CODE)]
