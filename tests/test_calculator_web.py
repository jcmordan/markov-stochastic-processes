"""The Gradio page of the web app: layout, reset, launch rules and the missing-Gradio fallback."""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from markov_labor import calculator_app as app  # noqa: E402
from markov_labor import calculator_web as web  # noqa: E402

DEFAULTS = web.AppDefaults(workers=1_000, job_loss_pct=1.41, at_least=20, exit_pct=20.0, months=6)
FORBIDDEN = ("λ", "μ", "σ", "P(", "E[", "Var", "≤", "≥")
HEADLESS = "Web app not launched here (headless/offline). Use the calculator above, or run in Colab."


class FakeDemo:
    """A stand-in for gr.Blocks that records what the launch code does."""

    def __init__(self, running=False, share_fails=False):
        self.is_running = running
        self.share_fails = share_fails
        self.calls: list[tuple] = []

    def close(self):
        self.calls.append(("close",))

    def launch(self, **kwargs):
        self.calls.append(("launch", kwargs))
        if kwargs.get("share") and self.share_fails:
            raise RuntimeError("no tunnel")
        return None, "http://127.0.0.1:7860", "https://abc.gradio.live" if kwargs.get("share") else None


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


def test_colab_falls_back_to_a_local_page_when_sharing_fails(said):
    demo = FakeDemo(share_fails=True)
    assert _launch(demo, True, {}, said) is True
    assert [call[1]["share"] for call in demo.calls] == [True, False]
    assert all(call[1]["inline"] for call in demo.calls)
    assert any("could not" in line.lower() and "share" in line.lower() for line in said)


def test_no_page_means_one_clear_message_whatever_the_gate_says(said):
    assert _launch(None, True, {}, said) is False
    assert said == [web.GRADIO_MISSING_LAUNCH]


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


def test_show_answer_returns_the_answer_and_the_visibility_of_each_input(gr):
    headline, math, figure, *updates = web.show_answer(app.JOBS, "binomial", "between", 1000, 1.41, 20, 10, 20)
    assert headline.startswith("## About a ") and "Show the math" in math and figure is not None
    assert [u["visible"] for u in updates] == [True, True, False, True, True]
    plt.close(figure)


def test_show_answer_clears_the_chart_on_bad_input(gr):
    headline, math, figure, *_ = web.show_answer(app.JOBS, "binomial", "at_least", -1, 1.41, 20, 10, 20)
    assert headline.startswith("Input error: ") and math == "" and figure is None


def test_the_reset_handler_returns_the_project_numbers(gr):
    updates = web.reset_inputs(DEFAULTS)
    assert updates[0]["value"] == app.JOBS
    assert [u["value"] for u in updates[3:8]] == [1_000, 1.41, 20, 10, 20]
    assert updates[2]["value"] == "at_least"
