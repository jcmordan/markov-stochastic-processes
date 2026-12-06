"""The Gradio page of the probability web app, and the rules for opening it.

Gradio is imported only inside the functions that need it, so this module (and `calculator_app.answer`)
loads and tests without it. The notebook calls `build_or_explain` (build cell) and `launch_app`
(launch cell); both print one plain line instead of raising when something is missing.
"""
from __future__ import annotations

import importlib
import subprocess
import sys
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from markov_labor import calculator_app as app
from markov_labor.calculator_app import JOBS, TIME

GRADIO_PIN = "gradio==6.32.0"
WEB_APP_ENV = "MARKOV_WEB_APP"  # set to "1" to open the page outside Colab
SHARE_HOURS = 72

HEADLESS_MESSAGE = "Web app not launched here (headless/offline). Use the calculator above, or run in Colab."
GRADIO_MISSING_BUILD = "Gradio is not installed here, so the web app was not built. Use the calculator above."
GRADIO_MISSING_LAUNCH = "Web app not available (Gradio is not installed). Use the calculator above."
BUILT_MESSAGE = "App built. Run the next cell to open it."
SHARE_FAILED = "Could not create a share link, so the page is open here only (no public link)."
SHARE_WARNING = (f"Warning: anyone with the link can use this page while this notebook runs "
                 f"(the link works for up to {SHARE_HOURS} hours). Share it only with people you trust.")

APP_TITLE = "Probability calculator"
HEADER = "# Ask a question about jobs; get the chance in one sentence"
SCENARIO_LABEL = "What do you want to know?"
QUESTION_LABEL = "Your question"
METHOD_LABEL = "How to estimate it"
ADVANCED_LABEL = "Advanced: estimation method"
MATH_LABEL = "Show the math"
CHART_LABEL = "Chart"
SHOW_BUTTON = "Show the answer"
RESET_BUTTON = "Reset to our numbers"

SCENARIO_CHOICES = (("How many workers lose their job next month", JOBS),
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

PAGE_TEXTS: tuple[str, ...] = (
    APP_TITLE, HEADER, SCENARIO_LABEL, QUESTION_LABEL, METHOD_LABEL, ADVANCED_LABEL, MATH_LABEL, CHART_LABEL,
    SHOW_BUTTON, RESET_BUTTON, HEADLESS_MESSAGE, GRADIO_MISSING_BUILD, GRADIO_MISSING_LAUNCH, BUILT_MESSAGE,
    SHARE_FAILED, SHARE_WARNING,
    *(label for label, _key in SCENARIO_CHOICES),
    *(label for choices in (*METHOD_CHOICES.values(), *QUESTION_CHOICES.values()) for label, _key in choices),
    *(label for labels in INPUT_LABELS.values() for label in labels.values()),
)

APP_CSS = """
.results-column { min-height: 360px; }
.headline h2 { font-size: 1.8rem; font-weight: 700; }
"""


@dataclass(frozen=True)
class AppDefaults:
    """The project numbers the page starts with (the notebook passes them in)."""

    workers: int
    job_loss_pct: float  # percent, e.g. 1.41
    at_least: int
    exit_pct: float  # percent chance of finding work each month
    months: int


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
                              a=10, b=defaults.at_least)
    return ScenarioValues(**common, chance=defaults.exit_pct, k=defaults.months, a=1, b=defaults.months)


def visible_inputs(scenario: str, question: str) -> dict[str, bool]:
    """Which inputs apply to the chosen scenario and question (the others are hidden, not greyed out)."""
    between = question == "between"
    return {"workers": scenario == JOBS, "chance": True, "k": not between, "a": between, "b": between}


# ---------------------------------------------------------------------------
# Handlers (Gradio is imported inside, only when the page runs)
# ---------------------------------------------------------------------------

def _input_updates(scenario: str, question: str) -> tuple[dict[str, Any], ...]:
    import gradio as gr

    visible = visible_inputs(scenario, question)
    return tuple(gr.update(visible=visible[name], label=INPUT_LABELS[scenario][name]) for name in INPUT_NAMES)


def show_answer(scenario, method, question, workers, chance, k, a, b) -> tuple:
    """Event handler: (headline, math, chart, then the visibility and labels of the five number boxes)."""
    import matplotlib.pyplot as plt

    plt.close("all")  # the previous chart is no longer needed; keeps memory flat in a long session
    result = app.answer(scenario, method, question, workers, chance, k, a, b)
    scenario = scenario if scenario in app.SCENARIOS else JOBS
    return (result.headline, result.math, result.figure, *_input_updates(scenario, question))


def scenario_updates(defaults: AppDefaults, scenario: str) -> tuple[dict[str, Any], ...]:
    """Updates for method, question and the five number boxes when a scenario is chosen."""
    import gradio as gr

    v = scenario_values(defaults, scenario)
    return (gr.update(choices=list(v.method_choices), value=v.method),
            gr.update(choices=list(v.question_choices), value=v.question),
            *(gr.update(value=value) for value in (v.workers, v.chance, v.k, v.a, v.b)))


def reset_inputs(defaults: AppDefaults) -> tuple[dict[str, Any], ...]:
    """Updates for scenario, method, question and the number boxes: every input back to the project numbers."""
    import gradio as gr

    return (gr.update(value=JOBS), *scenario_updates(defaults, JOBS))


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------

def launch_options() -> dict[str, Any]:
    """Theme, css and footer for `Blocks.launch` (Gradio 6 takes them there); the API link is left out."""
    import gradio as gr

    return {"theme": gr.themes.Soft(primary_hue="blue"), "css": APP_CSS, "footer_links": ["gradio"]}


def build_app(defaults: AppDefaults) -> Any:
    """Build the page and return the `gr.Blocks` (nothing is started). Raises ImportError without Gradio."""
    import gradio as gr

    start = scenario_values(defaults, JOBS)
    with gr.Blocks(title=APP_TITLE) as demo:
        gr.Markdown(HEADER)
        with gr.Row():
            with gr.Column(scale=1):
                scenario = gr.Radio(list(SCENARIO_CHOICES), value=JOBS, label=SCENARIO_LABEL)
                question = gr.Dropdown(list(start.question_choices), value=start.question, label=QUESTION_LABEL)
                labels = INPUT_LABELS[JOBS]
                workers = gr.Number(value=start.workers, label=labels["workers"])
                chance = gr.Number(value=start.chance, label=labels["chance"])
                k = gr.Number(value=start.k, label=labels["k"])
                a = gr.Number(value=start.a, label=labels["a"], visible=False)
                b = gr.Number(value=start.b, label=labels["b"], visible=False)
                with gr.Accordion(ADVANCED_LABEL, open=False):
                    method = gr.Radio(list(start.method_choices), value=start.method, label=METHOD_LABEL)
                show_button = gr.Button(SHOW_BUTTON, variant="primary")
                reset_button = gr.Button(RESET_BUTTON, variant="secondary")
            with gr.Column(scale=2, elem_classes=["results-column"]):
                headline = gr.Markdown(elem_classes=["headline"])
                with gr.Accordion(MATH_LABEL, open=False):
                    math = gr.Markdown()
        plot = gr.Plot(label=CHART_LABEL)
        _wire(demo, defaults, (scenario, method, question, workers, chance, k, a, b), (headline, math, plot),
              (show_button, reset_button))
    return demo


def _wire(demo: Any, defaults: AppDefaults, inputs: tuple, answers: tuple, buttons: tuple) -> None:
    """Connect every event to the same safe handler (no event writes a file or calls `record`/`save`)."""
    scenario, method, question, *numbers = inputs
    show_button, reset_button = buttons
    shown = [*answers, *numbers]
    show = {"fn": show_answer, "inputs": list(inputs), "outputs": shown, "api_name": False}
    scenario.input(lambda s: scenario_updates(defaults, s), scenario, [method, question, *numbers],
                   api_name=False).then(**show)
    reset = {"fn": lambda: reset_inputs(defaults), "inputs": None, "api_name": False,
             "outputs": [scenario, method, question, *numbers]}
    demo.load(**show)
    for control in (question, method):
        control.input(**show)
    for number in numbers:
        number.submit(**show)
    show_button.click(**show)
    reset_button.click(**reset).then(**show)


# ---------------------------------------------------------------------------
# Opening the page
# ---------------------------------------------------------------------------

def _install_gradio() -> None:
    """Colab only: install the pinned Gradio, then let Python see it."""
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", GRADIO_PIN], check=False)  # noqa: S603
    importlib.invalidate_caches()


def build_or_explain(defaults: AppDefaults, in_colab: bool, *, install: Callable[[], None] = _install_gradio,
                     say: Callable[[str], None] = print) -> Any:
    """Build the page; with no Gradio say so in one line and return None. Only Colab ever installs it."""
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


def _share_url(result: Any, demo: Any) -> str | None:
    if isinstance(result, tuple) and len(result) > 2:
        return result[2]
    return getattr(demo, "share_url", None)


def _launch_shared(demo: Any, options: dict[str, Any], say: Callable[[str], None]) -> None:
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


def launch_app(demo: Any, in_colab: bool, env: Mapping[str, str], *,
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
