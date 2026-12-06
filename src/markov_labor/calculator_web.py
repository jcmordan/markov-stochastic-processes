"""The Gradio page of the probability web app, and the rules for opening it.

Gradio is imported only inside the functions that need it, so this module (and `calculator_app.answer`)
loads and tests without it. The notebook calls `build_or_explain` (build cell) and `launch_app`
(launch cell); both print one plain line instead of raising when something is missing.
"""
from __future__ import annotations

import functools
import importlib
import os
import subprocess
import sys
from dataclasses import dataclass
from types import ModuleType
from typing import TYPE_CHECKING, Any, Callable, Mapping

import numpy as np

from markov_labor import calculator_app as app
from markov_labor import markov_app
from markov_labor.calculator_app import JOBS, TIME

if TYPE_CHECKING:  # typing only: Gradio is never imported at module load
    import gradio as gr
    from matplotlib.figure import Figure

GRADIO_PIN = "gradio==6.32.0"
ANALYTICS_ENV = "GRADIO_ANALYTICS_ENABLED"  # Gradio reads it when it is imported and again at launch
WEB_APP_ENV = "MARKOV_WEB_APP"  # set to "1" to open the page outside Colab
SHARE_HOURS = 72
PIP_TIMEOUT_SECONDS = 300
DEFAULT_MONTHS = 6  # starting "months" of the finding-work scenario
JOBS_FROM = 10  # starting "from" of the job-loss range
TIME_FROM = 1  # starting "from" month of the finding-work range

HEADLESS_MESSAGE = "Web app not launched here (headless/offline). Use the calculator above, or run in Colab."
GRADIO_MISSING_BUILD = "Gradio is not installed here, so the web app was not built. Use the calculator above."
GRADIO_MISSING_LAUNCH = "Web app not available (Gradio is not installed). Use the calculator above."
BUILT_MESSAGE = "App built. Run the next cell to open it."
SHARE_FAILED = "Could not create a share link, so the page is open here only (no public link)."
PIP_TIMEOUT_MESSAGE = (f"Installing Gradio took longer than {PIP_TIMEOUT_SECONDS} seconds, so it was stopped. "
                       "Check the internet connection.")
SHARE_WARNING = (f"Warning: anyone with the link can use this page while this notebook runs "
                 f"(the link works for up to {SHARE_HOURS} hours). Share it only with people you trust.")

APP_TITLE = "Probability calculator"
HEADER = "# Ask a question about jobs; get the answer in one sentence"
SCENARIO_LABEL = "What do you want to know?"
QUESTION_LABEL = "Your question"
METHOD_LABEL = "How to estimate it"
ADVANCED_LABEL = "Advanced: estimation method"
MATH_LABEL = "Show the math"
CHART_LABEL = "Chart"
SHOW_BUTTON = "Show the answer"
RESET_BUTTON = "Reset to our numbers"

START_SCENARIO = markov_app.SCENARIO_N_MONTHS  # the first screen, and what "Reset" goes back to
SCENARIO_CHOICES = (*((name, name) for name in markov_app.MARKOV_SCENARIOS),
                    ("How many workers lose their job next month", JOBS),
                    ("How long until an unemployed person finds work", TIME))
METHOD_CHOICES: dict[str, tuple[tuple[str, str], ...]] = {
    JOBS: (("Exact (Binomial)", "binomial"), ("Quick estimate (Poisson)", "poisson"),
           ("Bell-curve estimate (Normal approx.)", "normal")),
    TIME: (("Month by month (Geometric)", "geometric"), ("Continuous time (Exponential)", "exponential")),
}
QUESTION_CHOICES: dict[str, tuple[tuple[str, str], ...]] = {
    JOBS: (("Exactly this many lose their job", "equal"), ("This many or fewer lose their job", "at_most"),
           ("This many or more lose their job", "at_least"), ("Between two numbers lose their job", "between")),
    TIME: (("Finds work in exactly this month", "equal"), ("Finds work within this many months", "at_most"),
           ("Takes this many months or more", "at_least"), ("Finds work between two months", "between")),
}
START_QUESTION = {JOBS: "at_least", TIME: "at_most"}
INPUT_LABELS: dict[str, dict[str, str]] = {
    JOBS: {"workers": "Number of workers", "chance": "Chance of losing the job each month (%)",
           "k": "Number of workers who lose their job", "a": "From (number of workers)",
           "b": "To (number of workers)"},
    TIME: {"workers": "Number of workers", "chance": "Chance of finding work each month (%)",
           "k": "Month", "a": "From month", "b": "To month"},
}
INPUT_NAMES = ("workers", "chance", "k", "a", "b")
EXTRA_NAMES = ("question", "status", "months", "period", "advanced")  # the other parts that show or hide

PAGE_TEXTS: tuple[str, ...] = (
    APP_TITLE, HEADER, SCENARIO_LABEL, QUESTION_LABEL, METHOD_LABEL, ADVANCED_LABEL, MATH_LABEL, CHART_LABEL,
    SHOW_BUTTON, RESET_BUTTON, HEADLESS_MESSAGE, GRADIO_MISSING_BUILD, GRADIO_MISSING_LAUNCH, BUILT_MESSAGE,
    SHARE_FAILED, SHARE_WARNING, PIP_TIMEOUT_MESSAGE,
    markov_app.STATUS_LABEL, markov_app.MONTHS_LABEL, markov_app.PERIOD_LABEL,
    *(label for label, _key in markov_app.STATUS_CHOICES + markov_app.PERIOD_CHOICES),
    *(label for label, _key in SCENARIO_CHOICES),
    *(label for choices in (*METHOD_CHOICES.values(), *QUESTION_CHOICES.values()) for label, _key in choices),
    *(label for labels in INPUT_LABELS.values() for label in labels.values()),
)

APP_CSS = """
.results-column { min-height: 360px; }
.headline h2 { font-size: 1.8rem; font-weight: 700; }
"""


@dataclass(frozen=True, eq=False)
class MarkovDefaults:
    """The two fitted matrices and the starting inputs of the Markov questions (matrices in, never data)."""

    matrices: Mapping[str, np.ndarray]  # period key ("normal", "covid") -> 3x3 transition matrix
    status: str = "E"
    months: int = markov_app.DEFAULT_MARKOV_MONTHS
    period: str = "normal"


@dataclass(frozen=True)
class AppDefaults:
    """The project numbers the page starts with (the notebook passes them in)."""

    workers: int
    job_loss_pct: float  # percent, e.g. 1.41
    at_least: int
    exit_pct: float  # percent chance of finding work each month
    months: int = DEFAULT_MONTHS
    markov: MarkovDefaults | None = None


@dataclass(frozen=True)
class ScenarioValues:
    """Every input of the page for one scenario."""

    method_choices: tuple[tuple[str, str], ...]
    method: str
    question_choices: tuple[tuple[str, str], ...]
    question: str
    workers: float
    chance: float
    k: float
    a: float
    b: float


def scenario_values(defaults: AppDefaults, scenario: str) -> ScenarioValues:
    """The starting inputs of one scenario (what 'Reset to our numbers' puts back)."""
    common = {"method_choices": METHOD_CHOICES[scenario], "method": app.DEFAULT_METHOD[scenario],
              "question_choices": QUESTION_CHOICES[scenario], "question": START_QUESTION[scenario],
              "workers": defaults.workers}
    if scenario == JOBS:
        return ScenarioValues(**common, chance=defaults.job_loss_pct, k=defaults.at_least,
                              a=JOBS_FROM, b=defaults.at_least)
    return ScenarioValues(**common, chance=defaults.exit_pct, k=defaults.months, a=TIME_FROM, b=defaults.months)


def visible_inputs(scenario: str, question: str) -> dict[str, bool]:
    """Which inputs apply to the chosen scenario and question (the others are hidden, not greyed out)."""
    if scenario in markov_app.MARKOV_SCENARIOS:
        return dict.fromkeys(INPUT_NAMES, False)
    between = question == "between"
    return {"workers": scenario == JOBS, "chance": True, "k": not between, "a": between, "b": between}


def page_visibility(scenario: str, question: str) -> dict[str, bool]:
    """Which inputs show for the scenario: the five number boxes plus question, status, months, rules, method."""
    markov = scenario in markov_app.MARKOV_SCENARIOS
    n_months = scenario == markov_app.SCENARIO_N_MONTHS
    return {**visible_inputs(scenario, question), "question": not markov, "status": n_months,
            "months": n_months, "period": markov, "advanced": not markov}


def markov_of(defaults: AppDefaults) -> MarkovDefaults:
    """The Markov starting inputs; with none given the page still opens and says the matrices are missing."""
    return defaults.markov if defaults.markov is not None else MarkovDefaults({})


# ---------------------------------------------------------------------------
# Handlers (Gradio is imported inside, only when the page runs)
# ---------------------------------------------------------------------------

def import_gradio() -> ModuleType:
    """Import Gradio with its telemetry switched off first (the one place Gradio is imported).

    A user's own GRADIO_ANALYTICS_ENABLED is kept. Raises ImportError when Gradio is missing.
    """
    os.environ.setdefault(ANALYTICS_ENV, "False")
    return importlib.import_module("gradio")


def close_previous_figure(previous: Figure | None) -> None:
    """Close the one figure this visitor's last answer drew (never another visitor's)."""
    if previous is not None:
        import matplotlib.pyplot as plt

        plt.close(previous)


def _page_updates(scenario: str, question: str) -> tuple[dict[str, Any], ...]:
    """Show or hide every input for the scenario (hidden, not greyed out); the number boxes also get labels."""
    gr = import_gradio()
    visible = page_visibility(scenario, question)
    labels = INPUT_LABELS.get(scenario, {})
    numbers = tuple(gr.update(visible=visible[name], **({"label": labels[name]} if name in labels else {}))
                    for name in INPUT_NAMES)
    return numbers + tuple(gr.update(visible=visible[name]) for name in EXTRA_NAMES)


def show_answer(scenario: str, method: str, question: str, workers: float | None, chance: float | None,
                k: float | None, a: float | None, b: float | None, status: str | None, months: float | None,
                period: str | None, previous: Figure | None = None, *,
                matrices: Mapping[str, np.ndarray] | None = None,
                ) -> tuple[str, str, Figure | None, *tuple[dict[str, Any], ...], Figure | None]:
    """Event handler: headline, math, chart, ten visibility updates (five number boxes, question, status,
    months, rules, method), then the chart again.

    `previous` is the visitor's own last chart (kept in a per-visitor `gr.State`); it is closed here so
    charts do not pile up. The last item goes back into that state.
    """
    close_previous_figure(previous)
    if scenario in markov_app.MARKOV_SCENARIOS:
        result = markov_app.answer_markov(scenario, status, months, period, matrices)
    else:
        result = app.answer(scenario, method, question, workers, chance, k, a, b)
    shown = scenario if scenario in (*app.SCENARIOS, *markov_app.MARKOV_SCENARIOS) else JOBS
    return (result.headline, result.math, result.figure, *_page_updates(shown, question), result.figure)


def scenario_updates(defaults: AppDefaults, scenario: str) -> tuple[dict[str, Any], ...]:
    """Updates for method, question and the five number boxes when a scenario is chosen."""
    gr = import_gradio()
    if scenario in markov_app.MARKOV_SCENARIOS:  # the Markov inputs keep their values; the page just hides the rest
        return (gr.update(),) * (2 + len(INPUT_NAMES))
    v = scenario_values(defaults, scenario)
    return (gr.update(choices=list(v.method_choices), value=v.method),
            gr.update(choices=list(v.question_choices), value=v.question),
            *(gr.update(value=value) for value in (v.workers, v.chance, v.k, v.a, v.b)))


def reset_inputs(defaults: AppDefaults) -> tuple[dict[str, Any], ...]:
    """Updates for scenario, method, question, the number boxes, status, months and rules: the first screen."""
    gr = import_gradio()
    mk = markov_of(defaults)
    return (gr.update(value=START_SCENARIO), *scenario_updates(defaults, JOBS),
            *(gr.update(value=value) for value in (mk.status, mk.months, mk.period)))


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------

def launch_options() -> dict[str, Any]:
    """Theme, css and footer for `Blocks.launch` (Gradio 6 takes them there); the API link is left out."""
    gr = import_gradio()
    # enable_monitoring=False: the share link must not expose the /monitoring usage statistics.
    return {"theme": gr.themes.Soft(primary_hue="blue"), "css": APP_CSS, "footer_links": ["gradio"],
            "enable_monitoring": False}


def build_app(defaults: AppDefaults) -> gr.Blocks:
    """Build the page and return the `gr.Blocks` (nothing is started). Raises ImportError without Gradio."""
    gr = import_gradio()
    with gr.Blocks(title=APP_TITLE, analytics_enabled=False) as demo:
        gr.Markdown(HEADER)
        with gr.Row():
            with gr.Column(scale=1):
                inputs, advanced, buttons = _inputs_column(defaults)
            with gr.Column(scale=2, elem_classes=["results-column"]):
                headline = gr.Markdown(elem_classes=["headline"])
                with gr.Accordion(MATH_LABEL, open=False):
                    math = gr.Markdown()
        plot = gr.Plot(label=CHART_LABEL)
        last_figure = gr.State(None)  # per visitor: the chart to close when the next answer replaces it
        _wire(demo, defaults, inputs, advanced, (headline, math, plot), buttons, last_figure)
    return demo


def _inputs_column(defaults: AppDefaults) -> tuple[dict[str, Any], Any, tuple[Any, Any]]:
    """The left column: scenario, Markov inputs, distribution inputs, the method accordion and the buttons.

    Returns every input by name (scenario, status, months, period, question, workers..b, method), the
    advanced accordion and the two buttons. What shows at the start follows `page_visibility`.
    """
    gr = import_gradio()
    start, mk = scenario_values(defaults, JOBS), markov_of(defaults)
    shows = page_visibility(START_SCENARIO, start.question)
    labels = INPUT_LABELS[JOBS]
    c: dict[str, Any] = {"scenario": gr.Radio(list(SCENARIO_CHOICES), value=START_SCENARIO, label=SCENARIO_LABEL)}
    c["status"] = gr.Dropdown(list(markov_app.STATUS_CHOICES), value=mk.status, label=markov_app.STATUS_LABEL,
                              visible=shows["status"])
    c["months"] = gr.Number(value=mk.months, label=markov_app.MONTHS_LABEL, visible=shows["months"])
    c["period"] = gr.Radio(list(markov_app.PERIOD_CHOICES), value=mk.period, label=markov_app.PERIOD_LABEL,
                           visible=shows["period"])
    c["question"] = gr.Dropdown(list(start.question_choices), value=start.question, label=QUESTION_LABEL,
                                visible=shows["question"])
    for name, value in zip(INPUT_NAMES, (start.workers, start.chance, start.k, start.a, start.b)):
        c[name] = gr.Number(value=value, label=labels[name], visible=shows[name])
    with gr.Accordion(ADVANCED_LABEL, open=False, visible=shows["advanced"]) as advanced:
        c["method"] = gr.Radio(list(start.method_choices), value=start.method, label=METHOD_LABEL)
    buttons = (gr.Button(SHOW_BUTTON, variant="primary"), gr.Button(RESET_BUTTON, variant="secondary"))
    return c, advanced, buttons


def _wire(demo: gr.Blocks, defaults: AppDefaults, c: dict[str, Any], advanced: Any,
          answers: tuple[gr.components.Component, ...], buttons: tuple[gr.Button, gr.Button],
          last_figure: gr.State) -> None:
    """Connect every event to the same safe handler (no event writes a file or calls `record`/`save`)."""
    matrices = markov_of(defaults).matrices
    numbers = [c[name] for name in INPUT_NAMES]
    inputs = [c[name] for name in ("scenario", "method", "question", *INPUT_NAMES, "status", "months", "period")]
    outputs = [*answers, *numbers, *(advanced if name == "advanced" else c[name] for name in EXTRA_NAMES),
               last_figure]
    show = {"fn": lambda *values: show_answer(*values, matrices=matrices), "inputs": [*inputs, last_figure],
            "outputs": outputs, "api_name": False}
    c["scenario"].input(lambda s: scenario_updates(defaults, s), c["scenario"],
                        [c["method"], c["question"], *numbers], api_name=False).then(**show)
    reset = {"fn": lambda: reset_inputs(defaults), "inputs": None, "api_name": False,
             "outputs": [c["scenario"], c["method"], c["question"], *numbers,
                         c["status"], c["months"], c["period"]]}
    demo.load(**show)
    # `.input` (not `.change`): it fires only when the visitor edits, so Reset and a scenario switch,
    # which set values from code, do not run the handler a second time.
    for control in (c["question"], c["method"], c["status"], c["period"]):
        control.input(**show)
    for number in (*numbers, c["months"]):
        number.submit(**show)
    buttons[0].click(**show)
    buttons[1].click(**reset).then(**show)


# ---------------------------------------------------------------------------
# Opening the page
# ---------------------------------------------------------------------------

def install_gradio(say: Callable[[str], None] = print) -> None:
    """Colab only: install the pinned Gradio (stopped after PIP_TIMEOUT_SECONDS), then let Python see it."""
    try:
        subprocess.run([sys.executable, "-m", "pip", "-q", "install", GRADIO_PIN],  # noqa: S603
                       check=False, timeout=PIP_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        say(PIP_TIMEOUT_MESSAGE)
    importlib.invalidate_caches()


def build_or_explain(defaults: AppDefaults, in_colab: bool, *, install: Callable[[], None] | None = None,
                     say: Callable[[str], None] = print) -> gr.Blocks | None:
    """Build the page; with no Gradio say so in one line and return None. Only Colab ever installs it."""
    install = install or functools.partial(install_gradio, say=say)
    for attempt in range(2 if in_colab else 1):
        try:
            demo = build_app(defaults)
        except ImportError:
            if in_colab and attempt == 0:
                install()
            continue
        say(BUILT_MESSAGE)
        return demo
    say(GRADIO_MISSING_BUILD)
    return None


def _share_url(result: object, demo: gr.Blocks) -> str | None:
    """The public link from `launch`'s result (real Gradio returns None here when the tunnel fails)."""
    if isinstance(result, tuple) and len(result) > 2:
        return result[2]
    return getattr(demo, "share_url", None)


def _launch_shared(demo: gr.Blocks, options: dict[str, Any], say: Callable[[str], None]) -> None:
    """Colab: an open page is closed first, then a public link is tried; on failure a local page opens."""
    if getattr(demo, "is_running", False):
        demo.close()
    try:
        url = _share_url(demo.launch(share=True, inline=True, **options), demo)
    except (OSError, RuntimeError, ValueError):
        say(SHARE_FAILED)
        if getattr(demo, "is_running", False):
            demo.close()
        demo.launch(share=False, inline=True, **options)
        return
    if url:
        say(f"Share link: {url}")
        say(SHARE_WARNING)
    else:
        say(SHARE_FAILED)


def launch_app(demo: gr.Blocks | None, in_colab: bool, env: Mapping[str, str], *,
               say: Callable[[str], None] = print) -> bool:
    """Open the page where allowed (Colab, or MARKOV_WEB_APP=1); True if it was launched.

    Headless runs print one fallback line and never block, never share.
    """
    if demo is None:
        say(GRADIO_MISSING_LAUNCH)
        return False
    if not (in_colab or env.get(WEB_APP_ENV) == "1"):
        say(HEADLESS_MESSAGE)
        return False
    options = launch_options()
    if in_colab:
        _launch_shared(demo, options, say)
    else:
        demo.launch(share=False, inline=True, **options)
    return True
