"""Notebook cells: the live probability calculator (right after Topic 10, end of Part II)."""

CALC_MD = r"""
<a id="calc"></a>
## Probability calculator ★
Type the parameters; the answer updates live. Defaults are our labor-market numbers.

Pick a **distribution** and a **question**, then change any box that is enabled (the others do not apply, so they are greyed out).
The answer comes first, then the mean E, the variance Var, the formula with your numbers, and a chart with the asked region highlighted.
Try: *P(X = 15)*, *P(10 ≤ X ≤ 20)*, or switch to the **Normal approx.** to see the continuity correction next to the exact Binomial.
Nothing here is saved to the paper or the slides.
"""

CALC_CODE = r"""
from IPython.display import clear_output

from markov_labor import calculator as calc


class CalculatorPanel:
    # The live calculator. One class, so the notebook gets one new name instead of a dozen.
    BIG = 10 ** 9  # wide bounds: a bad value must reach the calculator and show its message, not be clamped
    PARAMS_USED = {"binomial": ("n", "q"), "poisson": ("lam",), "normal": ("n", "q"),
                   "geometric": ("p",), "exponential": ("rate",)}
    POINTS_USED = {"equal": ("k",), "at_most": ("k",), "at_least": ("k",), "between": ("a", "b")}
    EXPONENTIAL_POINT = {"k": "x", "a": "xa", "b": "xb"}

    def __init__(self) -> None:
        # Project values: the same variables as Topics 8-9 (nothing is typed twice).
        self.defaults = {
            "dist": "binomial", "query": "at_least", "n": WORKERS, "q": Q_JOB_LOSS, "lam": LOSERS_MEAN,
            "p": P_EXIT, "rate": RATE, "k": AT_LEAST, "a": 10, "b": AT_LEAST, "x": 6.0, "xa": 2.0, "xb": 6.0,
        }
        self.controls = self._make_controls()
        self.reset_button = widgets.Button(description="Reset to project values", tooltip="Put the project numbers back")
        self.out = widgets.Output()
        self.resetting = False  # while True, changes do not redraw (the reset redraws once)
        for widget in self.controls.values():
            widget.observe(self.refresh, names="value")
        self.reset_button.on_click(self.reset)
        self.layout = self._make_layout()

    def _int_box(self, key: str, label: str) -> widgets.BoundedIntText:
        return widgets.BoundedIntText(value=self.defaults[key], min=-self.BIG, max=self.BIG, description=label,
                                      style=WIDE, continuous_update=False)

    def _float_box(self, key: str, label: str, step: float) -> widgets.BoundedFloatText:
        return widgets.BoundedFloatText(value=self.defaults[key], min=-self.BIG, max=self.BIG, step=step,
                                        description=label, style=WIDE, continuous_update=False)

    def _make_controls(self) -> dict:
        options = [("Binomial", "binomial"), ("Poisson", "poisson"), ("Normal approx.", "normal"),
                   ("Geometric", "geometric"), ("Exponential", "exponential")]
        questions = [("P(X = k)", "equal"), ("P(X ≤ k)", "at_most"), ("P(X ≥ k)", "at_least"),
                     ("P(a ≤ X ≤ b)", "between")]
        return {
            "dist": widgets.ToggleButtons(options=options, value=self.defaults["dist"],
                                          description="Distribution", style=WIDE),
            "query": widgets.Dropdown(options=questions, value=self.defaults["query"],
                                      description="Question", style=WIDE),
            "n": self._int_box("n", "n (workers)"),
            "q": self._float_box("q", "q = P(E→U)", 0.0001),
            "lam": self._float_box("lam", "λ (job losers, nq)", 0.1),
            "p": self._float_box("p", "p = P(leave unemployment)", 0.0001),
            "rate": self._float_box("rate", "λ (per month)", 0.01),
            "k": self._int_box("k", "k (job losers, or months)"),
            "a": self._int_box("a", "a (low end)"),
            "b": self._int_box("b", "b (high end)"),
            "x": self._float_box("x", "x (months)", 0.5),
            "xa": self._float_box("xa", "a (months)", 0.5),
            "xb": self._float_box("xb", "b (months)", 0.5),
        }

    def _make_layout(self) -> widgets.VBox:
        c = self.controls
        return widgets.VBox([
            widgets.HBox([c["dist"], c["query"]]),  # Distribution + Question
            widgets.HBox([c["n"], c["q"], c["lam"], c["p"], c["rate"]]),  # parameters
            widgets.HBox([c["k"], c["a"], c["b"], c["x"], c["xa"], c["xb"], self.reset_button]),  # points, reset last
            self.out])

    def read_values(self) -> dict:
        return {key: widget.value for key, widget in self.controls.items()}

    def calculator_arguments(self, v: dict) -> dict:
        # Turn the widget values into the arguments of calculator.calculate.
        point = (lambda key: v[self.EXPONENTIAL_POINT[key]]) if v["dist"] == "exponential" else (lambda key: v[key])
        shared = {"k": point("k"), "a": point("a"), "b": point("b")}
        own = {"binomial": {"n": v["n"], "p": v["q"]}, "normal": {"n": v["n"], "p": v["q"]},
               "poisson": {"rate": v["lam"]}, "geometric": {"p": v["p"]}, "exponential": {"rate": v["rate"]}}
        return {**own[v["dist"]], **shared}

    def render(self, v: dict) -> None:
        # One answer: the bold probability, the numbers, the formula, then the chart.
        try:
            result = calc.calculate(v["dist"], v["query"], **self.calculator_arguments(v))
        except ValueError as error:
            print(f"Input error: {error}")
            return
        display(Markdown(f"**{result.event} = {calc.format_probability(result.probability)}**"))
        print(f"E = {result.mean:.4g}   Var = {result.variance:.4g}   σ = {result.sd:.4g}")
        print(f"Formula: {result.formula}")
        if result.exact_binomial is not None:
            print(f"Exact Binomial for the same question: {calc.format_probability(result.exact_binomial)}")
        for text in (result.warning, result.note):
            if text:
                print(f"Note: {text}")
        show(plots.plot_calculator(result))

    def refresh(self, *_) -> None:
        if self.resetting:
            return
        v = self.read_values()
        used = set(self.PARAMS_USED[v["dist"]]) | {
            self.EXPONENTIAL_POINT[key] if v["dist"] == "exponential" else key for key in self.POINTS_USED[v["query"]]}
        for key, widget in self.controls.items():
            widget.disabled = key not in used and key not in ("dist", "query")
        with self.out:
            clear_output(wait=True)
            self.render(v)

    def reset(self, _=None) -> None:
        self.resetting = True
        try:
            for key, widget in self.controls.items():
                widget.value = self.defaults[key]
        finally:  # even if a widget refuses a value, the panel must keep answering
            self.resetting = False
        self.refresh()


calculator_panel = CalculatorPanel()
display(calculator_panel.layout)
calculator_panel.refresh()
"""

CALC_CHECK_CODE = r"""
# Check: with the project defaults, the calculator gives the same numbers as Topics 8 and 9.
from markov_labor import PROB_TOL


def check_calculator_defaults() -> None:
    checks = {
        "Binomial P(X >= 20) = BINOM_TAIL (Topic 8)":
            (calc.calculate("binomial", "at_least", n=WORKERS, p=Q_JOB_LOSS, k=AT_LEAST).probability, BINOM_TAIL),
        "Poisson P(X >= 20) = POISSON_TAIL (Topic 8)":
            (calc.calculate("poisson", "at_least", rate=LOSERS_MEAN, k=AT_LEAST).probability, POISSON_TAIL),
        "Normal approx. P(X >= 20) = normal_tail.probability (Topic 9)":
            (calc.calculate("normal", "at_least", n=WORKERS, p=Q_JOB_LOSS, k=AT_LEAST).probability,
             normal_tail.probability),
    }
    for label, (from_calculator, from_topic) in checks.items():
        passed = abs(from_calculator - from_topic) <= PROB_TOL
        print(f"{'PASS' if passed else 'FAIL'}: {label}: calculator {from_calculator:.6f}, topic {from_topic:.6f}")
        assert passed, label


check_calculator_defaults()
"""

CELLS_CALCULATOR = [("md", CALC_MD), ("code", CALC_CODE), ("code", CALC_CHECK_CODE)]
