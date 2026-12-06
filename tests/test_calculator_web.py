"""The Gradio page of the web app: layout, reset, launch rules and the missing-Gradio fallback."""
import importlib.util
import inspect
import os
import subprocess
import sys

from types import SimpleNamespace

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from markov_labor import calculator_app as app  # noqa: E402
from markov_labor import calculator_web as web  # noqa: E402
from markov_labor import markov_app  # noqa: E402

P_NORMAL = np.array([[0.90, 0.05, 0.05], [0.30, 0.50, 0.20], [0.10, 0.05, 0.85]])
P_COVID = np.array([[0.80, 0.15, 0.05], [0.20, 0.60, 0.20], [0.10, 0.10, 0.80]])
MARKOV = web.MarkovDefaults({"normal": P_NORMAL, "covid": P_COVID})
DEFAULTS = web.AppDefaults(workers=1_000, job_loss_pct=1.41, at_least=20, exit_pct=20.0, months=6, markov=MARKOV)
FORBIDDEN = ("λ", "μ", "σ", "P(", "E[", "Var", "≤", "≥")
N_MONTHS = markov_app.SCENARIO_N_MONTHS
LONG_RUN = markov_app.SCENARIO_LONG_RUN
DISTRIBUTION_ARGS = ("binomial", "at_least", 1000, 1.41, 20, 10, 20)  # method, question, workers ... b


@pytest.fixture()
def fake_gr(monkeypatch):
    """A stand-in for Gradio: `update` returns its keywords, so handlers run without the real package."""
    monkeypatch.setattr(web, "import_gradio", lambda: SimpleNamespace(update=lambda **kwargs: kwargs))


def _ask(scenario, status="E", months=6, period="normal", previous=None, matrices=MARKOV.matrices):
    """Call the page handler the way the page does: every input, then the visitor's last chart."""
    method, question, *numbers = DISTRIBUTION_ARGS
    return web.show_answer(scenario, method, question, *numbers, status, months, period, previous,
                           matrices=matrices)
HEADLESS = "Web app not launched here (headless/offline). Use the calculator above, or run in Colab."


class FakeDemo:
    """A stand-in for gr.Blocks that records what the launch code does.

    Real Gradio does not raise when the tunnel fails: it returns no share link and the local page stays open
    (share_fails="no_link"). "raise" models a launch that does raise; the code handles both.
    """

    def __init__(self, running=False, share_fails=None):
        self.is_running = running
        self.share_fails = share_fails
        self.calls: list[tuple] = []

    def close(self):
        self.calls.append(("close",))

    def launch(self, **kwargs):
        self.calls.append(("launch", kwargs))
        if kwargs.get("share") and self.share_fails == "raise":
            raise RuntimeError("no tunnel")
        shared = kwargs.get("share") and self.share_fails is None
        return None, "http://127.0.0.1:7860", "https://abc.gradio.live" if shared else None


@pytest.fixture()
def said(monkeypatch):
    monkeypatch.setattr(web, "launch_options", lambda: {"theme": "soft-blue", "footer_links": ["gradio"]})
    lines: list[str] = []
    return lines


def _launch(demo, in_colab, env, said):
    return web.launch_app(demo, in_colab, env, say=said.append)


# ---- scenario defaults, reset and visibility (no Gradio needed) ----

def test_the_jobs_scenario_starts_with_the_project_numbers():
    values = web.scenario_values(DEFAULTS, app.JOBS)
    assert (values.method, values.question) == ("binomial", "at_least")
    assert (values.workers, values.chance, values.k, values.a, values.b) == (1_000, 1.41, 20, 10, 20)
    assert [key for _label, key in values.question_choices] == list(app.calc.QUERIES)
    assert [key for _label, key in values.method_choices] == ["binomial", "poisson", "normal"]


def test_the_time_scenario_starts_with_the_finding_work_numbers():
    values = web.scenario_values(DEFAULTS, app.TIME)
    assert (values.method, values.question) == ("geometric", "at_most")
    assert (values.chance, values.k, values.a, values.b) == (20.0, 6, 1, 6)
    assert [key for _label, key in values.method_choices] == ["geometric", "exponential"]


def test_the_default_inputs_give_an_answer_without_an_error():
    values = web.scenario_values(DEFAULTS, app.JOBS)
    result = app.answer(app.JOBS, values.method, values.question, values.workers, values.chance,
                        values.k, values.a, values.b)
    assert result.headline.startswith("## About a ")
    plt.close(result.figure)


@pytest.mark.parametrize("scenario, question, expected", [
    (app.JOBS, "at_least", {"workers": True, "chance": True, "k": True, "a": False, "b": False}),
    (app.JOBS, "between", {"workers": True, "chance": True, "k": False, "a": True, "b": True}),
    (app.TIME, "equal", {"workers": False, "chance": True, "k": True, "a": False, "b": False}),
    (app.TIME, "between", {"workers": False, "chance": True, "k": False, "a": True, "b": True}),
])
def test_only_the_inputs_that_apply_are_visible(scenario, question, expected):
    assert web.visible_inputs(scenario, question) == expected


def test_every_text_on_the_page_is_plain():
    assert len(web.PAGE_TEXTS) > 20
    assert [text for text in web.PAGE_TEXTS if any(token in text for token in FORBIDDEN)] == []
    for scenario in app.SCENARIOS:
        values = web.scenario_values(DEFAULTS, scenario)
        labels = [label for label, _key in values.question_choices + values.method_choices]
        assert [text for text in labels if any(token in text for token in FORBIDDEN)] == []


# ---- launch rules ----

def test_headless_run_does_not_launch_and_prints_the_fallback_line(said):
    demo = FakeDemo()
    assert _launch(demo, False, {}, said) is False
    assert said == [HEADLESS]
    assert demo.calls == []


def test_the_opt_in_flag_launches_locally_without_a_share_link(said):
    demo = FakeDemo()
    assert _launch(demo, False, {"MARKOV_WEB_APP": "1"}, said) is True
    assert demo.calls == [("launch", {"share": False, "inline": True, "theme": "soft-blue",
                                      "footer_links": ["gradio"]})]


def test_any_other_flag_value_does_not_launch(said):
    assert _launch(FakeDemo(), False, {"MARKOV_WEB_APP": "0"}, said) is False


def test_colab_launches_with_a_share_link_and_warns_about_public_access(said):
    demo = FakeDemo()
    assert _launch(demo, True, {}, said) is True
    assert demo.calls[0][1]["share"] is True and demo.calls[0][1]["inline"] is True
    text = "\n".join(said)
    assert "https://abc.gradio.live" in text
    assert "anyone with the link" in text.lower()


def test_colab_closes_an_app_that_is_already_open_first(said):
    demo = FakeDemo(running=True)
    _launch(demo, True, {}, said)
    assert [call[0] for call in demo.calls] == ["close", "launch"]


def test_colab_does_not_close_when_nothing_is_open(said):
    demo = FakeDemo(running=False)
    _launch(demo, True, {}, said)
    assert [call[0] for call in demo.calls] == ["launch"]


def test_colab_keeps_the_local_page_and_says_so_when_gradio_returns_no_share_link(said):
    demo = FakeDemo(share_fails="no_link")
    assert _launch(demo, True, {}, said) is True
    assert [call[1]["share"] for call in demo.calls] == [True]  # the page is already open locally
    assert said == [web.SHARE_FAILED]


def test_colab_falls_back_to_a_local_page_when_sharing_fails(said):
    demo = FakeDemo(share_fails="raise")
    assert _launch(demo, True, {}, said) is True
    assert [call[1]["share"] for call in demo.calls] == [True, False]
    assert all(call[1]["inline"] for call in demo.calls)
    assert any("could not" in line.lower() and "share" in line.lower() for line in said)


def test_no_page_means_one_clear_message_whatever_the_gate_says(said):
    assert _launch(None, True, {}, said) is False
    assert said == [web.GRADIO_MISSING_LAUNCH]


# ---- telemetry, pip timeout, figures, one build_app (no Gradio needed) ----

def test_gradio_is_imported_only_after_its_analytics_are_switched_off(monkeypatch):
    monkeypatch.setenv(web.ANALYTICS_ENV, "placeholder")
    monkeypatch.delenv(web.ANALYTICS_ENV)
    seen: list[str | None] = []

    class EmptyLoader:
        def create_module(self, spec):
            return None

        def exec_module(self, module):
            return None

    class Finder:
        def find_spec(self, name, path=None, target=None):
            if name != "gradio":
                return None
            seen.append(os.environ.get(web.ANALYTICS_ENV))
            return importlib.util.spec_from_loader(name, EmptyLoader())

    monkeypatch.delitem(sys.modules, "gradio", raising=False)
    monkeypatch.setattr(sys, "meta_path", [Finder(), *sys.meta_path])
    try:
        assert web.import_gradio().__name__ == "gradio"
    finally:
        sys.modules.pop("gradio", None)  # never leave the fake behind (monkeypatch restores a real one)
    assert seen == ["False"]


def test_a_telemetry_choice_made_by_the_user_is_kept(monkeypatch):
    monkeypatch.setenv(web.ANALYTICS_ENV, "True")
    monkeypatch.setitem(sys.modules, "gradio", sys)  # any module: only the environment is under test
    web.import_gradio()
    assert os.environ[web.ANALYTICS_ENV] == "True"


def test_the_pip_install_has_a_timeout_and_a_stalled_install_says_so_once(monkeypatch):
    calls: list[dict] = []

    def stalled(command, **kwargs):
        calls.append(kwargs)
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(web.subprocess, "run", stalled)
    lines: list[str] = []
    web.install_gradio(say=lines.append)
    assert calls[0]["timeout"] == web.PIP_TIMEOUT_SECONDS == 300
    assert lines == [web.PIP_TIMEOUT_MESSAGE]


def test_a_stalled_pip_install_in_colab_ends_with_the_missing_gradio_message(monkeypatch):
    def stalled(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(web.subprocess, "run", stalled)
    monkeypatch.setitem(sys.modules, "gradio", None)
    lines: list[str] = []
    assert web.build_or_explain(DEFAULTS, True, say=lines.append) is None
    assert lines == [web.PIP_TIMEOUT_MESSAGE, web.GRADIO_MISSING_BUILD]


def test_only_the_figure_a_visitor_replaced_is_closed():
    mine, other = plt.figure(), plt.figure()
    try:
        web.close_previous_figure(mine)
        assert not plt.fignum_exists(mine.number)
        assert plt.fignum_exists(other.number)
    finally:
        plt.close(other)


def test_closing_nothing_is_fine():
    web.close_previous_figure(None)


@pytest.mark.parametrize("not_a_figure", ["all", 1, "", object()])
def test_a_value_that_is_not_a_figure_closes_nothing(not_a_figure):
    other = plt.figure()
    try:
        web.close_previous_figure(not_a_figure)
        assert plt.fignum_exists(other.number)
    finally:
        plt.close(other)


def test_the_page_has_one_public_build_entry_and_the_defaults_have_named_values():
    assert not hasattr(app, "build_app")
    defaults = web.AppDefaults(workers=1_000, job_loss_pct=1.41, at_least=20, exit_pct=20.0)
    assert defaults.months == web.DEFAULT_MONTHS
    values = web.scenario_values(defaults, app.TIME)
    assert (values.a, values.b) == (web.TIME_FROM, web.DEFAULT_MONTHS)
    assert web.scenario_values(defaults, app.JOBS).a == web.JOBS_FROM


# ---- Gradio missing ----

def test_missing_gradio_gives_one_message_and_no_exception(monkeypatch):
    monkeypatch.setitem(sys.modules, "gradio", None)
    lines: list[str] = []
    installs: list[int] = []
    demo = web.build_or_explain(DEFAULTS, False, install=lambda: installs.append(1), say=lines.append)
    assert demo is None
    assert lines == [web.GRADIO_MISSING_BUILD]
    assert installs == []  # never installs outside Colab


def test_colab_installs_gradio_once_when_the_import_fails(monkeypatch):
    monkeypatch.setitem(sys.modules, "gradio", None)
    lines: list[str] = []
    installs: list[int] = []
    demo = web.build_or_explain(DEFAULTS, True, install=lambda: installs.append(1), say=lines.append)
    assert demo is None and installs == [1]
    assert lines == [web.GRADIO_MISSING_BUILD]


def test_the_handler_works_without_gradio(monkeypatch):
    monkeypatch.setitem(sys.modules, "gradio", None)
    assert app.answer(app.JOBS, "binomial", "at_least", 1000, 1.41, 20, 10, 20).figure is not None
    plt.close("all")


# ---- the page itself (needs Gradio) ----

@pytest.fixture(scope="module")
def gr():
    return pytest.importorskip("gradio")


@pytest.fixture(scope="module")
def demo(gr):
    return web.build_app(DEFAULTS)


def _blocks_of(demo, kind):
    return [block for block in demo.blocks.values() if isinstance(block, kind)]


def test_build_app_returns_blocks_without_starting_a_server(gr, demo):
    assert isinstance(demo, gr.Blocks)
    assert demo.is_running is False


def test_the_page_has_one_primary_button_and_one_secondary_reset(gr, demo):
    buttons = {b.value: b.variant for b in _blocks_of(demo, gr.Button)}
    assert buttons == {"Show the answer": "primary", "Reset to our numbers": "secondary"}


def test_the_math_and_the_advanced_method_start_closed(gr, demo):
    accordions = {a.label: a.open for a in _blocks_of(demo, gr.Accordion)}
    assert accordions == {"Show the math": False, "Advanced: estimation method": False}


def test_the_page_has_a_chart_and_serves_no_files(gr, demo):
    assert len(_blocks_of(demo, gr.Plot)) == 1
    assert _blocks_of(demo, gr.File) == [] and _blocks_of(demo, gr.UploadButton) == []


def test_the_page_texts_are_the_ones_checked_for_plain_language(gr, demo):
    labels = {getattr(b, "label", None) for b in demo.blocks.values()}
    values = {getattr(b, "value", None) for b in _blocks_of(demo, gr.Button)}
    shown = {text for text in labels | values if text}
    assert shown <= set(web.PAGE_TEXTS)


def test_launch_options_carry_the_theme_and_hide_the_api_page(gr):
    options = web.launch_options()
    assert options["theme"] is not None
    assert "api" not in options["footer_links"]
    assert "min-height" in options["css"]


def test_launch_turns_monitoring_off_so_the_share_link_shows_no_usage_statistics(gr):
    assert web.launch_options()["enable_monitoring"] is False


def test_the_page_has_its_telemetry_switched_off(gr, demo):
    assert demo.analytics_enabled is False


def test_the_page_state_closes_a_visitors_chart_when_the_visitor_leaves(gr, demo):
    (state,) = _blocks_of(demo, gr.State)
    assert state.delete_callback is web.close_previous_figure
    figure = plt.figure()
    state.delete_callback(figure)
    assert not plt.fignum_exists(figure.number)


def _show_events(demo, gr):
    """Every event that calls the answer handler: they all end by writing the visitor's chart state."""
    events = [fn for fn in demo.fns.values() if fn.outputs and isinstance(fn.outputs[-1], gr.State)]
    assert len(events) >= 8  # page load, five controls, six number boxes, the button, and after Reset
    return events


def _name_of(component):
    """The page name (as in `INPUT_NAMES` / `EXTRA_NAMES`) of a component, found from its label."""
    labels = {**{label: name for name, label in web.INPUT_LABELS[app.JOBS].items()},
              web.QUESTION_LABEL: "question", markov_app.STATUS_LABEL: "status",
              markov_app.MONTHS_LABEL: "months", markov_app.PERIOD_LABEL: "period",
              web.ADVANCED_LABEL: "advanced", web.METHOD_LABEL: "method", web.SCENARIO_LABEL: "scenario"}
    return labels[component.label]


def test_every_answer_event_sends_the_handler_inputs_in_the_order_of_its_parameters(gr, demo):
    parameters = [name for name, p in inspect.signature(web.show_answer).parameters.items()
                  if p.kind is not inspect.Parameter.KEYWORD_ONLY]  # `matrices` is passed by the page itself
    assert parameters[-1] == "previous"
    for event in _show_events(demo, gr):
        assert isinstance(event.inputs[-1], gr.State)
        assert [_name_of(c) for c in event.inputs[:-1]] == parameters[:-1]


def test_every_answer_event_writes_the_handler_outputs_in_the_order_it_returns_them(gr, demo):
    for event in _show_events(demo, gr):
        headline, math, plot, *updated, state = event.outputs
        assert isinstance(headline, gr.Markdown) and isinstance(math, gr.Markdown) and isinstance(plot, gr.Plot)
        assert [_name_of(c) for c in updated] == [*web.INPUT_NAMES, *web.EXTRA_NAMES]
        assert isinstance(state, gr.State)


@pytest.mark.parametrize("scenario", [N_MONTHS, LONG_RUN, app.JOBS, app.TIME])
def test_the_page_handler_answers_each_scenario_and_fills_every_output_it_names(gr, demo, scenario):
    for event in _show_events(demo, gr):
        values = {_name_of(c): c.value for c in event.inputs[:-1]}
        values["scenario"] = scenario
        if scenario in app.SCENARIOS:
            start = web.scenario_values(DEFAULTS, scenario)
            values.update(method=start.method, question=start.question, workers=start.workers,
                          chance=start.chance, k=start.k, a=start.a, b=start.b)
        order = [_name_of(c) for c in event.inputs[:-1]]
        result = event.fn(*(values[name] for name in order), None)
        assert len(result) == len(event.outputs)
        assert result[0].startswith("## ") and result[1].startswith("**Show the math**")
        assert result[2] is not None and result[-1] is result[2]
        shows = web.page_visibility(scenario, values["question"])
        for component, update in zip(event.outputs[3:-1], result[3:-1]):
            assert update["visible"] == shows[_name_of(component)]
        plt.close(result[2])


def test_build_app_gets_gradio_only_through_import_gradio(monkeypatch):
    calls: list[int] = []

    def blocked():
        calls.append(1)
        raise ImportError("no gradio here")

    monkeypatch.setattr(web, "import_gradio", blocked)
    with pytest.raises(ImportError):
        web.build_app(DEFAULTS)
    assert calls == [1]


def test_the_page_has_the_markov_inputs_with_the_n_month_defaults(gr, demo):
    by_label = {getattr(b, "label", None): b for b in demo.blocks.values()}
    status, months, period = (by_label[t] for t in ("Today's status", "Months from now", "Which rules?"))
    assert (status.value, months.value, period.value) == ("E", 6, "normal")
    assert [key for _label, key in period.choices] == ["normal", "covid"]
    scenario = by_label[web.SCENARIO_LABEL]
    assert scenario.value == N_MONTHS and len(scenario.choices) == 4
    assert by_label["Your question"].visible is False and by_label[web.ADVANCED_LABEL].visible is False
    assert by_label["Number of workers"].visible is False


def test_build_app_without_matrices_still_builds(gr):
    bare = web.AppDefaults(workers=1_000, job_loss_pct=1.41, at_least=20, exit_pct=20.0)
    assert isinstance(web.build_app(bare), gr.Blocks)


def test_show_answer_returns_the_answer_and_the_visibility_of_each_input(gr):
    headline, math, figure, *updates, kept = web.show_answer(
        app.JOBS, "binomial", "between", 1000, 1.41, 20, 10, 20, "E", 6, "normal")
    assert headline.startswith("## About a ") and "Show the math" in math and figure is not None
    assert [u["visible"] for u in updates[:5]] == [True, True, False, True, True]
    assert [u["visible"] for u in updates[5:]] == [True, False, False, False, True]  # question ... accordion
    assert kept is figure  # the visitor's own state holds the figure to close next time
    plt.close(figure)


def test_show_answer_clears_the_chart_on_bad_input(gr):
    headline, math, figure, *_ = web.show_answer(
        app.JOBS, "binomial", "at_least", -1, 1.41, 20, 10, 20, "E", 6, "normal")
    assert headline.startswith("Input error: ") and math == "" and figure is None


def test_show_answer_closes_only_the_figure_it_replaces(gr):
    previous, someone_elses = plt.figure(), plt.figure()
    *_, new_figure = _ask(app.JOBS, previous=previous)
    try:
        assert not plt.fignum_exists(previous.number)
        assert plt.fignum_exists(someone_elses.number)
        assert plt.fignum_exists(new_figure.number)
    finally:
        plt.close(someone_elses)
        plt.close(new_figure)


def test_the_reset_handler_returns_the_project_numbers(gr):
    updates = web.reset_inputs(DEFAULTS)
    assert [u["value"] for u in updates[3:8]] == [1_000, 1.41, 20, 10, 20]
    assert updates[2]["value"] == "at_least"


# ---- Markov scenarios: defaults, visibility, reset, dispatch, per-visitor figures ----

def test_the_page_opens_on_the_n_month_question_with_four_scenarios_markov_first():
    assert web.START_SCENARIO == N_MONTHS
    assert [key for _label, key in web.SCENARIO_CHOICES] == [N_MONTHS, LONG_RUN, app.JOBS, app.TIME]
    assert (MARKOV.status, MARKOV.months, MARKOV.period) == ("E", 6, "normal")
    assert web.MarkovDefaults({}).months == markov_app.DEFAULT_MARKOV_MONTHS
    assert web.AppDefaults(workers=1, job_loss_pct=1.0, at_least=1, exit_pct=1.0).markov is None


def test_the_first_screen_headline_is_a_sentence_and_a_percent(fake_gr):
    headline, _math, figure, *_ = _ask(web.START_SCENARIO, MARKOV.status, MARKOV.months, MARKOV.period)
    chance = markov_app.status_chances("E", 6, P_NORMAL)[1]
    assert headline.startswith(f"## About a {app.percent_text(chance)} chance")
    assert "If employed today, the chance of being unemployed in 6 months, with normal-years rules." in headline
    assert figure is not None
    plt.close(figure)


def test_the_header_asks_for_one_sentence():
    assert web.HEADER == "# Ask a question about jobs; get the answer in one sentence"


def test_the_scenario_message_points_at_the_list():
    assert app.SCENARIO_MESSAGE == "Choose one of the scenarios in the list."


@pytest.mark.parametrize("scenario, expected", [
    (N_MONTHS, {"workers": False, "chance": False, "k": False, "a": False, "b": False, "question": False,
                "status": True, "months": True, "period": True, "advanced": False}),
    (LONG_RUN, {"workers": False, "chance": False, "k": False, "a": False, "b": False, "question": False,
                "status": False, "months": False, "period": True, "advanced": False}),
    (app.JOBS, {"workers": True, "chance": True, "k": True, "a": False, "b": False, "question": True,
                "status": False, "months": False, "period": False, "advanced": True}),
    (app.TIME, {"workers": False, "chance": True, "k": True, "a": False, "b": False, "question": True,
                "status": False, "months": False, "period": False, "advanced": True}),
])
def test_each_scenario_shows_only_its_own_inputs(scenario, expected):
    assert web.page_visibility(scenario, "at_least") == expected


def test_a_markov_answer_hides_the_distribution_inputs_and_shows_its_own(fake_gr):
    headline, math, figure, *updates, kept = _ask(N_MONTHS)
    numbers, extras = updates[:5], dict(zip(("question", "status", "months", "period", "advanced"), updates[5:]))
    assert [u["visible"] for u in numbers] == [False] * 5
    assert {name: u["visible"] for name, u in extras.items()} == {
        "question": False, "status": True, "months": True, "period": True, "advanced": False}
    assert kept is figure
    plt.close(figure)


def test_switching_to_a_markov_scenario_leaves_the_distribution_inputs_alone(fake_gr):
    assert web.scenario_updates(DEFAULTS, N_MONTHS) == ({},) * 7
    assert web.scenario_updates(DEFAULTS, LONG_RUN) == ({},) * 7


def test_switching_back_to_a_distribution_scenario_restores_its_values(fake_gr):
    method, question, *numbers = web.scenario_updates(DEFAULTS, app.JOBS)
    assert (method["value"], question["value"]) == ("binomial", "at_least")
    assert [u["value"] for u in numbers] == [1_000, 1.41, 20, 10, 20]


def test_reset_returns_to_the_first_screen(fake_gr):
    scenario, *rest = web.reset_inputs(DEFAULTS)
    assert scenario["value"] == N_MONTHS
    assert [u["value"] for u in rest[2:7]] == [1_000, 1.41, 20, 10, 20]
    assert [u["value"] for u in rest[7:]] == ["E", 6, "normal"]


def test_reset_without_matrices_still_returns_the_markov_defaults(fake_gr):
    bare = web.AppDefaults(workers=1_000, job_loss_pct=1.41, at_least=20, exit_pct=20.0)
    assert [u["value"] for u in web.reset_inputs(bare)[8:]] == ["E", markov_app.DEFAULT_MARKOV_MONTHS, "normal"]


def test_the_long_run_scenario_answers_with_the_unemployment_rate(fake_gr):
    headline, _math, figure, *_ = _ask(LONG_RUN, period="covid")
    assert headline.startswith("## An unemployment rate of about ")
    plt.close(figure)


def test_a_markov_answer_closes_only_the_visitors_previous_figure(fake_gr):
    previous, someone_elses = plt.figure(), plt.figure()
    *_, new_figure = _ask(N_MONTHS, previous=previous)
    try:
        assert not plt.fignum_exists(previous.number)
        assert plt.fignum_exists(someone_elses.number)
        assert plt.fignum_exists(new_figure.number)
    finally:
        plt.close(someone_elses)
        plt.close(new_figure)


def test_a_markov_input_error_clears_the_chart_and_the_state_and_closes_the_previous_figure(fake_gr):
    previous, someone_elses = plt.figure(), plt.figure()
    headline, math, figure, *_, kept = _ask(N_MONTHS, months=0, previous=previous)
    try:
        assert headline == f"Input error: {markov_app.MONTHS_MESSAGE}"
        assert math == "" and figure is None and kept is None
        assert not plt.fignum_exists(previous.number)
        assert plt.fignum_exists(someone_elses.number)
    finally:
        plt.close(someone_elses)


def test_a_markov_question_without_matrices_gives_one_plain_error(fake_gr):
    headline, _math, figure, *_ = _ask(N_MONTHS, matrices=None)
    assert headline == f"Input error: {markov_app.NO_MATRICES_MESSAGE}" and figure is None


def test_the_page_defaults_hold_read_only_copies_of_the_matrices():
    mine = {"normal": P_NORMAL.copy(), "covid": P_COVID.copy()}
    defaults = web.MarkovDefaults(mine)
    with pytest.raises(ValueError):
        defaults.matrices["normal"][0, 0] = 0.0
    mine["normal"][0, 0] = 0.0  # the caller's own array is still theirs to change ...
    assert defaults.matrices["normal"][0, 0] == P_NORMAL[0, 0]  # ... and the page default does not follow
    assert mine["covid"].flags.writeable and defaults.matrices["covid"] is not mine["covid"]


def test_the_page_defaults_still_answer_with_read_only_matrices():
    headline, *_ = _answer_with(web.MarkovDefaults({"normal": P_NORMAL, "covid": P_COVID}).matrices)
    assert headline.startswith("## About a ")


def _answer_with(matrices):
    result = markov_app.answer_markov(N_MONTHS, "E", 6, "normal", matrices)
    plt.close(result.figure)
    return result


def test_every_new_label_is_in_the_plain_text_list():
    new_texts = {markov_app.STATUS_LABEL, markov_app.MONTHS_LABEL, markov_app.PERIOD_LABEL, N_MONTHS, LONG_RUN,
                 *(label for label, _key in markov_app.STATUS_CHOICES + markov_app.PERIOD_CHOICES)}
    assert new_texts <= set(web.PAGE_TEXTS)
    assert [t for t in new_texts if any(token in t for token in FORBIDDEN)] == []
