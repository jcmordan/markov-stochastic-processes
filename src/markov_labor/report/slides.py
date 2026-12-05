"""Build the presentation (PowerPoint) from outputs/: figures (PNG) and numbers (results.json).

Each slide function draws one slide in the house style (slides_layout.py). The words come from a text
catalog per language (slides_text_en.py, slides_text_es.py), so both decks share one layout and can never
drift apart: the catalogs only hold text, this module only holds geometry.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

from pptx.enum.text import PP_ALIGN
from pptx.util import Pt

from markov_labor import STATES
from markov_labor.exports import FIGURES_DIR
from markov_labor.report import SLIDES_PPTX, SLIDES_PPTX_ES
from markov_labor.report import numbers as nb
from markov_labor.report import slides_cover, slides_text_en, slides_text_es
from markov_labor.report.slides_layout import (
    AMBER, BLUE, INK, NAVY, PERIOD_RGB, RED, SLATE, STATE_RGB, TEAL, TITLE_FONT, Box, add_bullets, add_callout,
    add_card, add_color_block, add_footer, add_formula, add_image, add_kpi, add_kpi_row, add_line, add_notes,
    add_table, add_tag, add_text, add_title, blank_slide, new_presentation,
)

COLAB_URL = "colab.research.google.com/github/jcmordan/markov-stochastic-processes/blob/main/demo.ipynb"
REPO_URL = "github.com/jcmordan/markov-stochastic-processes"
MEMBERS = slides_cover.MEMBERS
N = dict[str, str]  # the named numbers
T = dict[str, Any]  # the texts of one slide
CATALOGS: dict[str, ModuleType] = {"en": slides_text_en, "es": slides_text_es}
OUTPUTS: dict[str, Path] = {"en": SLIDES_PPTX, "es": SLIDES_PPTX_ES}
BAR_LEFT, BAR_WIDTH = 1.2, 9.0  # inverse-transform diagram (inches)
EXAMPLE_U = 0.62  # example uniform draw; it falls in the U block of the U row


def fig(name: str) -> Path:
    return FIGURES_DIR / f"{name}.png"


KPI_COLORS = (BLUE, TEAL, AMBER)


def _kpis(slide, box: Box, items, colors=KPI_COLORS, gap: float = 0.18, value_size: float = 24) -> None:
    """KPI cards from catalog items (label, value, caption); the colors are chosen here, not in the text."""
    add_kpi_row(slide, box, [(*item, color) for item, color in zip(items, colors)], gap, value_size)


def _page(prs, t: T):
    """A content slide with header, title, takeaway, topic tag and speaker notes."""
    s = blank_slide(prs)
    add_title(s, t["title"], t.get("takeaway", ""))
    if t.get("tag"):
        add_tag(s, t["tag"])
    add_notes(s, t["notes"])
    return s


# ---------------------------------------------------------------------------
# Slides
# ---------------------------------------------------------------------------

def slide_cover(prs, n: N, t: T) -> None:
    s = blank_slide(prs)
    slides_cover.draw_cover(s, n, t)
    add_notes(s, t["notes"])


def slide_story(prs, n: N, t: T) -> None:
    s = _page(prs, t)
    colors = (PERIOD_RGB["normal"], PERIOD_RGB["covid"], PERIOD_RGB["recovery"])
    width = (12.13 - 2 * 0.3) / 3
    for k, ((head, value, caption, reality), color) in enumerate(zip(t["tiles"], colors)):
        left = 0.6 + k * (width + 0.3)
        add_card(s, Box(left, 2.55, width, 2.75), color, accent_side="top")
        add_text(s, Box(left, 2.8, width, 0.35), head, 13, bold=True, color=color, align=PP_ALIGN.CENTER,
                 spacing=100)
        add_text(s, Box(left, 3.2, width, 0.85), value, 40, bold=True, color=NAVY, font=TITLE_FONT,
                 align=PP_ALIGN.CENTER)
        add_text(s, Box(left + 0.2, 4.1, width - 0.4, 0.35), caption, 11.5, color=SLATE, align=PP_ALIGN.CENTER)
        add_text(s, Box(left + 0.2, 4.55, width - 0.4, 0.4), reality, 14, bold=True, color=INK,
                 align=PP_ALIGN.CENTER)
    add_callout(s, Box(0.6, 5.55, 12.13, 0.85), t["punchline"], "info", 15)


def slide_coverage(prs, n: N, t: T) -> None:
    s = _page(prs, t)
    rows = [t["header"]]
    rows += [(block, _format_topics(row.topics), shown, _format_numbers(coverage_slide_numbers(row)))
             for row, (block, shown) in zip(COVERAGE, t["blocks"])]
    add_table(s, Box(0.6, 2.55, 12.13, 3.3), rows, size=12, col_widths=(3.3, 0.9, 6.63, 1.3))
    add_text(s, Box(0.6, 6.1, 9.6, 0.4), t["footnote"], 11, color=SLATE)


def slide_data(prs, n: N, t: T) -> None:
    s = _page(prs, t)
    add_card(s, Box(0.6, 2.55, 6.0, 4.0))
    add_bullets(s, Box(0.8, 2.72, 5.65, 3.75), t["bullets"], size=13)
    for k, (state, name) in enumerate(zip(STATES, t["states"])):
        left = 6.95 + k * 1.97
        add_color_block(s, Box(left, 2.55, 1.8, 0.75), STATE_RGB[state], state, size=22, rounded=True)
        add_text(s, Box(left - 0.1, 3.33, 2.0, 0.45), name, 10.5, color=SLATE, align=PP_ALIGN.CENTER)
    _kpis(s, Box(6.95, 3.95, 5.78, 1.25), t["kpis"], value_size=22)
    add_formula(s, Box(6.95, 5.45, 5.78, 0.75), t["formula"], 18)


def slide_rv(prs, n: N, t: T) -> None:
    s = _page(prs, t)
    add_formula(s, Box(0.6, 2.55, 4.45, 0.6), "Xₜ ∈ {E, U, N}", 18)
    items = [(f"P({state})", n[f"RPmf{state}"], "", STATE_RGB[state]) for state in STATES]
    add_kpi_row(s, Box(0.6, 3.3, 4.45, 0.95), items, gap=0.12, value_size=17)
    add_text(s, Box(0.6, 4.3, 4.45, 0.3), t["pmf_caption"], 10.5, color=SLATE, align=PP_ALIGN.CENTER)
    add_bullets(s, Box(0.6, 4.8, 4.45, 1.75), t["bullets"], size=13)
    add_image(s, fig("fig02_pmf_latest"), Box(5.3, 2.55, 7.43, 4.0))


def slide_expectation(prs, n: N, t: T) -> None:
    s = _page(prs, t)
    add_bullets(s, Box(0.6, 2.55, 6.25, 2.65), t["bullets"], size=13.5)
    add_formula(s, Box(0.6, 5.35, 3.05, 0.65), t["gain"], 15)
    add_formula(s, Box(3.8, 5.35, 3.05, 0.65), "c* = q · B", 18)
    add_kpi(s, Box(7.2, 2.55, 5.53, 1.6), t["kpi_label"], n["RFairPremium"], t["kpi_caption"], TEAL, 32)
    _kpis(s, Box(7.2, 4.35, 5.53, 1.15), t["kpis"], value_size=18)
    add_callout(s, Box(7.2, 5.7, 5.53, 0.85), t["edge"], "note", 12)


def slide_joint(prs, n: N, t: T) -> None:
    s = _page(prs, t)
    add_image(s, fig("fig05_joint_vs_product"), Box(0.6, 2.55, 6.9, 4.0))
    _kpis(s, Box(7.75, 2.55, 4.98, 1.2), t["kpis"], gap=0.12, value_size=19)
    add_bullets(s, Box(7.75, 3.95, 4.98, 1.25), t["bullets"], size=13)
    add_callout(s, Box(7.75, 5.3, 4.98, 1.25), t["cov_text"], "warn", 12.5, align=PP_ALIGN.LEFT,
                title=t["cov_title"])


def slide_jensen(prs, n: N, t: T) -> None:
    s = _page(prs, t)
    add_formula(s, Box(0.6, 2.55, 5.6, 0.6), t["g"], 16)
    add_formula(s, Box(0.6, 3.3, 5.6, 0.6), "E[g(T)] ≤ g(E[T])", 18)
    _kpis(s, Box(0.6, 4.1, 5.6, 1.2), t["kpis"], (TEAL, AMBER, RED), gap=0.12, value_size=20)
    add_bullets(s, Box(0.6, 5.45, 5.6, 1.1), t["bullets"], size=12.5)
    add_image(s, fig("fig07_jensen"), Box(6.5, 2.55, 6.23, 4.0))


def slide_durations(prs, n: N, t: T) -> None:
    s = _page(prs, t)
    _kpis(s, Box(0.6, 2.55, 4.6, 1.2), t["kpis"], gap=0.12, value_size=19)
    add_formula(s, Box(0.6, 3.95, 4.6, 0.6), "P(T > k) = (1 − p)ᵏ = e^(−λk)", 15)
    add_bullets(s, Box(0.6, 4.7, 4.6, 0.85), t["bullets"], size=12.5)
    add_callout(s, Box(0.6, 5.6, 4.6, 0.95), t["real_text"], "warn", 12, align=PP_ALIGN.LEFT,
                title=t["real_title"])
    add_image(s, fig("fig08_09_durations"), Box(5.45, 2.55, 7.28, 4.0))


def slide_cdf(prs, n: N, t: T) -> None:
    s = _page(prs, t)
    add_image(s, fig("fig10_cdf_income"), Box(0.6, 2.55, 5.95, 2.95))
    add_image(s, fig("fig10_cdf_duration"), Box(6.78, 2.55, 5.95, 2.95))
    for k, (text, size) in enumerate(t["formulas"]):
        add_formula(s, Box(0.6 + k * 3.25, 5.7, 3.05, 0.65), text, size)


def slide_randomness(prs, n: N, t: T) -> None:
    s = _page(prs, t)
    _kpis(s, Box(0.6, 2.55, 5.6, 1.15), t["kpis"], (BLUE, TEAL), gap=0.15, value_size=22)
    add_formula(s, Box(6.5, 2.55, 6.23, 1.15), t["rule"], 15)
    add_text(s, Box(0.6, 3.9, 9.0, 0.35), t["from_u"], 13, bold=True, color=SLATE)
    widths = [float(n[f"RPNormalU{b}"]) for b in STATES]
    left = BAR_LEFT
    for state, width in zip(STATES, widths):
        add_color_block(s, Box(left, 4.35, width * BAR_WIDTH, 0.85), STATE_RGB[state], f"{state}  {width:.3f}")
        left += width * BAR_WIDTH
    add_text(s, Box(BAR_LEFT - 0.3, 5.22, 0.6, 0.35), "0", 12, color=SLATE, align=PP_ALIGN.CENTER)
    add_text(s, Box(BAR_LEFT + BAR_WIDTH - 0.3, 5.22, 0.6, 0.35), "1", 12, color=SLATE, align=PP_ALIGN.CENTER)
    u_x = BAR_LEFT + EXAMPLE_U * BAR_WIDTH
    marker = add_line(s, u_x, 4.2, u_x, 5.3, INK, 3)
    marker.line.width = Pt(3)
    add_text(s, Box(u_x - 0.8, 5.22, 1.6, 0.35), f"u = {EXAMPLE_U}", 12, bold=True, align=PP_ALIGN.CENTER)
    add_callout(s, Box(0.6, 5.75, 9.6, 0.75), t["example"], "info", 13)


def slide_lln(prs, n: N, t: T) -> None:
    s = _page(prs, t)
    add_image(s, fig("fig12_lln"), Box(0.6, 2.55, 7.2, 3.0))
    add_image(s, fig("fig12_no_compensation"), Box(8.0, 2.55, 4.73, 3.0))
    add_callout(s, Box(0.6, 5.7, 4.6, 0.85), t["share"], "info", 12.5)
    add_callout(s, Box(5.4, 5.7, 4.8, 0.85), t["streaks"], "note", 12.5)


def slide_clt(prs, n: N, t: T) -> None:
    s = _page(prs, t)
    add_image(s, fig("fig11_clt"), Box(0.6, 2.55, 8.0, 2.95))
    add_image(s, fig("fig_mc_error"), Box(8.8, 2.55, 3.93, 2.95))
    _kpis(s, Box(0.6, 5.65, 5.9, 0.95), t["kpis"], gap=0.12, value_size=17)
    add_callout(s, Box(6.7, 5.65, 3.5, 0.95), t["mc"], "info", 11.5)


def slide_linear_algebra(prs, n: N, t: T) -> None:
    s = _page(prs, t)
    add_bullets(s, Box(0.6, 2.55, 6.1, 3.15), t["bullets"], size=13)
    add_formula(s, Box(0.6, 5.85, 3.0, 0.65), "(AB)ᵢⱼ = Σₖ Aᵢₖ Bₖⱼ", 16)
    add_formula(s, Box(3.75, 5.85, 3.0, 0.65), "π(t+1) = π(t) P", 16)
    rows = [t["table_header"]]
    rows += [(f"{t['from']} {a}", *(n[f"RPNormal{a}{b}"] for b in STATES)) for a in STATES]
    add_table(s, Box(7.0, 2.55, 5.73, 1.9), rows, size=14)
    _kpis(s, Box(7.0, 4.7, 5.73, 1.2), t["kpis"], (BLUE, TEAL), gap=0.15, value_size=19)


def slide_transition(prs, n: N, t: T) -> None:
    s = _page(prs, t)
    add_image(s, fig("fig18_transition_matrices"), Box(0.6, 2.55, 12.13, 3.15))
    add_formula(s, Box(0.6, 5.85, 5.5, 0.7), "P̂ᵢⱼ = nᵢⱼ ÷ Σₖ nᵢₖ", 18)
    add_callout(s, Box(6.3, 5.85, 3.9, 0.7), t["mle"], "info", 12.5)


def slide_learn(prs, n: N, t: T) -> None:
    s = _page(prs, t)
    _kpis(s, Box(0.6, 2.55, 4.6, 1.25), t["kpis"], (PERIOD_RGB["normal"], NAVY), gap=0.15, value_size=22)
    add_formula(s, Box(0.6, 4.0, 4.6, 0.6), "π(t) = π(0) Pᵗ    ·    π P = π", 15)
    add_bullets(s, Box(0.6, 4.75, 4.6, 1.8), t["bullets"], size=12.5)
    add_image(s, fig("fig20_convergence_starts"), Box(5.45, 2.55, 7.28, 4.0))


def slide_break(prs, n: N, t: T) -> None:
    s = _page(prs, t)
    add_image(s, fig("fig19_covid_forecast"), Box(0.6, 2.55, 7.4, 3.0))
    add_image(s, fig("fig_monthly_e_to_u"), Box(8.2, 2.55, 4.53, 3.0))
    _kpis(s, Box(0.6, 5.65, 5.5, 0.95), t["kpis"], (PERIOD_RGB["normal"], NAVY, PERIOD_RGB["covid"]),
          gap=0.12, value_size=17)
    add_callout(s, Box(6.3, 5.65, 3.9, 0.95), t["homogeneity"], "warn", 11.5)


def slide_recover(prs, n: N, t: T) -> None:
    s = _page(prs, t)
    _kpis(s, Box(0.6, 2.55, 4.6, 1.25), t["kpis"], (PERIOD_RGB["recovery"], NAVY), gap=0.15, value_size=22)
    _kpis(s, Box(0.6, 4.0, 4.6, 1.2), t["kpis_more"], (TEAL, STATE_RGB["N"]), gap=0.15, value_size=19)
    add_callout(s, Box(0.6, 5.4, 4.6, 1.15), t["lesson"], "info", 12.5)
    add_image(s, fig("fig20_stationary_by_period"), Box(5.45, 2.55, 7.28, 4.0))


def slide_sensitivity(prs, n: N, t: T) -> None:
    s = _page(prs, t)
    add_image(s, fig("fig_sensitivity"), Box(0.6, 2.55, 5.6, 4.0))
    _kpis(s, Box(6.5, 2.55, 6.23, 1.15), t["kpis"], (TEAL, BLUE, RED), gap=0.12, value_size=20)
    add_card(s, Box(6.5, 3.9, 6.23, 2.65), RED)
    add_text(s, Box(6.75, 3.98, 5.8, 0.35), t["limits_title"], 14, bold=True, color=NAVY)
    add_bullets(s, Box(6.75, 4.38, 5.85, 2.1), t["limits"], size=12.5)


def slide_conclusions(prs, n: N, t: T) -> None:
    s = _page(prs, t)
    width = (12.13 - 2 * 0.3) / 3
    for k, ((head, bullets), color) in enumerate(zip(t["cards"], (BLUE, AMBER, TEAL))):
        left = 0.6 + k * (width + 0.3)
        add_card(s, Box(left, 2.55, width, 2.9), color, accent_side="top")
        add_text(s, Box(left, 2.75, width, 0.4), head, 15, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
        add_bullets(s, Box(left + 0.2, 3.25, width - 0.35, 2.15), bullets, size=12)
    add_callout(s, Box(0.6, 5.65, 9.6, 0.85), t["message"], "info", 13)


def slide_demo(prs, n: N, t: T) -> None:
    s = _page(prs, t)
    add_card(s, Box(0.6, 2.55, 12.13, 1.45), BLUE)
    add_text(s, Box(0.8, 2.7, 11.8, 0.6), t["open"], 24, bold=True, color=BLUE, font=TITLE_FONT,
             align=PP_ALIGN.CENTER)
    add_text(s, Box(0.8, 3.35, 11.8, 0.4), COLAB_URL, 13, color=SLATE, align=PP_ALIGN.CENTER)
    _kpis(s, Box(0.6, 4.25, 7.6, 1.2), t["kpis"], gap=0.15, value_size=22)
    add_kpi(s, Box(8.4, 4.25, 4.33, 1.2), t["repo_label"], REPO_URL, t["repo_caption"], NAVY, 11)
    add_text(s, Box(0.6, 5.8, 9.6, 0.6), t["thanks"], 26, bold=True, color=BLUE, font=TITLE_FONT,
             align=PP_ALIGN.CENTER)


# ---------------------------------------------------------------------------
# Coverage map (where each topic is) and the deck
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CoverageRow:
    """One block of the assignment: its topics and the slides that show it (words are in the catalogs)."""

    topics: tuple[int, ...]
    slide_makers: tuple[Callable, ...]


def coverage_slide_numbers(row: CoverageRow) -> list[int]:
    """1-based slide numbers of the row's slides, from their place in SLIDES."""
    return sorted(SLIDES.index(make) + 1 for make in row.slide_makers)


def _format_numbers(numbers: list[int]) -> str:
    """[4, 5] -> '4–5'; [9, 10, 11] -> '9–11'; [6, 7, 9] -> '6, 7, 9'."""
    contiguous = numbers == list(range(numbers[0], numbers[-1] + 1))
    if contiguous and len(numbers) > 1:
        return f"{numbers[0]}–{numbers[-1]}"
    return ", ".join(map(str, numbers))


def _format_topics(topics: tuple[int, ...]) -> str:
    return f"{topics[0]}–{topics[-1]}"


SLIDES: list[Callable] = [
    slide_cover, slide_story, slide_coverage, slide_data, slide_rv, slide_expectation, slide_joint,
    slide_jensen, slide_durations, slide_cdf, slide_randomness, slide_lln, slide_clt, slide_linear_algebra,
    slide_transition, slide_learn, slide_break, slide_recover, slide_sensitivity, slide_conclusions, slide_demo,
]

COVERAGE: tuple[CoverageRow, ...] = (
    CoverageRow((1, 2, 3, 4), (slide_rv, slide_expectation)),
    CoverageRow((5, 6, 7, 8, 9, 10), (slide_joint, slide_jensen, slide_durations, slide_cdf)),
    CoverageRow((11, 12, 13), (slide_randomness, slide_lln, slide_clt)),
    CoverageRow((14, 15, 16, 17), (slide_linear_algebra,)),
    CoverageRow((18, 19, 20), (slide_transition, slide_learn, slide_break, slide_recover)),
)


def slide_key(make: Callable) -> str:
    """The catalog key of a slide function: slide_story -> 'story'."""
    return make.__name__.removeprefix("slide_")


def build_slides(output: Path | None = None, results_path: Path | None = None, lang: str = "en") -> Path:
    """Build every slide from results.json and the PNG figures, in one language. Returns the .pptx path."""
    nb.check_language(lang)
    results = nb.load_results() if results_path is None else nb.load_results(results_path)
    numbers = nb.build_numbers(results, lang)
    texts = CATALOGS[lang].texts(numbers)
    prs = new_presentation()
    for number, make_slide in enumerate(SLIDES, start=1):
        make_slide(prs, numbers, texts[slide_key(make_slide)])
        if number > 1:
            add_footer(prs.slides[-1], number, texts["common"]["footer_left"], texts["common"]["footer_right"])
    target = OUTPUTS[lang] if output is None else Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    prs.save(target)
    return target
