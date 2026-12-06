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

# Project values: the same variables as Topics 8-9 (nothing is typed twice).
CALC_DEFAULTS = {
    "dist": "binomial", "query": "at_least", "n": WORKERS, "q": Q_JOB_LOSS, "lam": LOSERS_MEAN,
    "p": P_EXIT, "rate": RATE, "k": AT_LEAST, "a": 10, "b": AT_LEAST, "x": 6.0, "xa": 2.0, "xb": 6.0,
}
BIG = 10 ** 9  # wide bounds: a bad value must reach the calculator and show its message, not be clamped
PARAMS_USED = {"binomial": ("n", "q"), "poisson": ("lam",), "normal": ("n", "q"),
               "geometric": ("p",), "exponential": ("rate",)}
POINTS_USED = {"equal": ("k",), "at_most": ("k",), "at_least": ("k",), "between": ("a", "b")}
EXPONENTIAL_POINT = {"k": "x", "a": "xa", "b": "xb"}


def int_box(key: str, label: str) -> widgets.BoundedIntText:
    return widgets.BoundedIntText(value=CALC_DEFAULTS[key], min=-BIG, max=BIG, description=label,
                                  style=WIDE, continuous_update=False)


def float_box(key: str, label: str, step: float) -> widgets.BoundedFloatText:
    return widgets.BoundedFloatText(value=CALC_DEFAULTS[key], min=-BIG, max=BIG, step=step, description=label,
                                    style=WIDE, continuous_update=False)


controls = {
    "dist": widgets.ToggleButtons(options=[("Binomial", "binomial"), ("Poisson", "poisson"), ("Normal approx.", "normal"),
                                           ("Geometric", "geometric"), ("Exponential", "exponential")],
                                  value=CALC_DEFAULTS["dist"], description="Distribution", style=WIDE),
    "query": widgets.Dropdown(options=[("P(X = k)", "equal"), ("P(X ≤ k)", "at_most"), ("P(X ≥ k)", "at_least"),
                                       ("P(a ≤ X ≤ b)", "between")],
                              value=CALC_DEFAULTS["query"], description="Question", style=WIDE),
    "n": int_box("n", "n (workers)"),
    "q": float_box("q", "q = P(E→U)", 0.0001),
    "lam": float_box("lam", "λ (job losers, nq)", 0.1),
    "p": float_box("p", "p = P(leave unemployment)", 0.0001),
    "rate": float_box("rate", "λ (per month)", 0.01),
    "k": int_box("k", "k (job losers, or months)"),
    "a": int_box("a", "a (low end)"),
    "b": int_box("b", "b (high end)"),
    "x": float_box("x", "x (months)", 0.5),
    "xa": float_box("xa", "a (months)", 0.5),
    "xb": float_box("xb", "b (months)", 0.5),
}
reset_button = widgets.Button(description="Reset to project values", tooltip="Put the project numbers back")
calc_out = widgets.Output()
resetting = {"on": False}  # while True, changes do not redraw (the reset redraws once)


def read_values() -> dict:
    return {key: widget.value for key, widget in controls.items()}


def calculator_arguments(v: dict) -> dict:
    # Turn the widget values into the arguments of calculator.calculate.
    point = (lambda key: v[EXPONENTIAL_POINT[key]]) if v["dist"] == "exponential" else (lambda key: v[key])
    shared = {"k": point("k"), "a": point("a"), "b": point("b")}
    own = {"binomial": {"n": v["n"], "p": v["q"]}, "normal": {"n": v["n"], "p": v["q"]},
           "poisson": {"rate": v["lam"]}, "geometric": {"p": v["p"]}, "exponential": {"rate": v["rate"]}}
    return {**own[v["dist"]], **shared}


def render_calculator(v: dict) -> None:
    # One answer: the bold probability, the numbers, the formula, then the chart.
    try:
        result = calc.calculate(v["dist"], v["query"], **calculator_arguments(v))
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


def refresh(*_) -> None:
    if resetting["on"]:
        return
    v = read_values()
    used = set(PARAMS_USED[v["dist"]]) | {EXPONENTIAL_POINT[key] if v["dist"] == "exponential" else key
                                         for key in POINTS_USED[v["query"]]}
    for key, widget in controls.items():
        widget.disabled = key not in used and key not in ("dist", "query")
    with calc_out:
        clear_output(wait=True)
        render_calculator(v)


def reset(_) -> None:
    resetting["on"] = True
    for key, widget in controls.items():
        widget.value = CALC_DEFAULTS[key]
    resetting["on"] = False
    refresh()


for widget in controls.values():
    widget.observe(refresh, names="value")
reset_button.on_click(reset)
display(widgets.VBox([controls["dist"], widgets.HBox([controls["query"], reset_button]),
                      widgets.HBox([controls["n"], controls["q"], controls["lam"], controls["p"], controls["rate"]]),
                      widgets.HBox([controls["k"], controls["a"], controls["b"]]),
                      widgets.HBox([controls["x"], controls["xa"], controls["xb"]]), calc_out]))
refresh()
"""

CALC_CHECK_CODE = r"""
# Check: with the project defaults, the calculator gives the same numbers as Topics 8 and 9.
from markov_labor import PROB_TOL

DEFAULT_CHECKS = {
    "Binomial P(X >= 20) = BINOM_TAIL (Topic 8)":
        (calc.calculate("binomial", "at_least", n=WORKERS, p=Q_JOB_LOSS, k=AT_LEAST).probability, BINOM_TAIL),
    "Poisson P(X >= 20) = POISSON_TAIL (Topic 8)":
        (calc.calculate("poisson", "at_least", rate=LOSERS_MEAN, k=AT_LEAST).probability, POISSON_TAIL),
    "Normal approx. P(X >= 20) = normal_tail.probability (Topic 9)":
        (calc.calculate("normal", "at_least", n=WORKERS, p=Q_JOB_LOSS, k=AT_LEAST).probability, normal_tail.probability),
}
for name, (from_calculator, from_topic) in DEFAULT_CHECKS.items():
    passed = abs(from_calculator - from_topic) <= PROB_TOL
    print(f"{'PASS' if passed else 'FAIL'}: {name}: calculator {from_calculator:.6f}, topic {from_topic:.6f}")
    assert passed, name
"""

CELLS_CALCULATOR = [("md", CALC_MD), ("code", CALC_CODE), ("code", CALC_CHECK_CODE)]
