"""Notebook cells: the probability web app (after "Reproducible checks", before "Summary")."""

WEBAPP_MD = r"""
<a id="webapp"></a>
## Probability web app ★
The same calculator as a simple web page for people who do not read formulas: ask a question about jobs, get the chance in **one sentence**.
The math is hidden under "Show the math". Nothing here is saved to the paper or the slides.

- **Cell 1** builds the page (it needs the `gradio` package; Colab installs it for you).
- **Cell 2** opens it. In Colab it also makes a **share link**: anyone with the link can use it while this notebook runs.
- Offline or headless, cell 2 only prints a short note, and the calculator above still works.
"""

BUILD_CODE = r"""
from markov_labor import calculator_web

WEB_DEFAULTS = calculator_web.AppDefaults(
    workers=WORKERS, job_loss_pct=Q_JOB_LOSS * 100, at_least=AT_LEAST, exit_pct=P_EXIT * 100, months=6)
web_demo = calculator_web.build_or_explain(WEB_DEFAULTS, IN_COLAB)
"""

LAUNCH_MD = r"""
**Open the page.** In Colab this makes a public link; anyone with the link can use it while this notebook runs.
It only does calculations (no files, no saving).
"""

LAUNCH_CODE = r"""
calculator_web.launch_app(web_demo, IN_COLAB, os.environ)
"""

CELLS_WEBAPP = [("md", WEBAPP_MD), ("code", BUILD_CODE), ("md", LAUNCH_MD), ("code", LAUNCH_CODE)]
