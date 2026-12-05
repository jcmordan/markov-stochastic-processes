"""The cover slide, in the style of the group's UASD covers.

Left: banner, spaced kicker, big navy title, course code between rules, a title card, group, teacher,
members and date. Right: a navy diagonal panel with the project's own visual, a heatmap of the
normal-years transition matrix P and the two key formulas (instead of a stock photo).
"""
from __future__ import annotations

from typing import Any

from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches

from markov_labor import STATES
from markov_labor.report.slides_layout import (
    BANNER, BAR, BLUE, INK, MATH_FONT, NAVY, SLATE, TITLE_FONT, WHITE, Box, add_card, add_line, add_table,
    add_text,
)

MEMBERS = [
    ("Jhonatan Inoa Otero", "100801326"),
    ("Juan Carlos Mordan", "CF5810"),
    ("Rafael Guitian Terrero", "100834627"),
    ("Marvin de la Cruz", "100839170"),
    ("Jesus Adalberto Rivera Martínez", "100834304"),
]
COLUMN = Box(0.6, 0.0, 8.2, 7.5)  # the left text column
CENTER = PP_ALIGN.CENTER
PANEL_TEXT = RGBColor(0xC9, 0xDA, 0xF5)
HEAT_LOW = (0x16, 0x3E, 0x8A)
HEAT_HIGH = (0x4F, 0x9B, 0xFF)
CELL = 0.74  # heatmap cell size (inches)


def _polygon(slide, points: list[tuple[float, float]], color: RGBColor) -> None:
    """A filled polygon (points in inches)."""
    builder = slide.shapes.build_freeform(Inches(points[0][0]), Inches(points[0][1]), scale=1.0)
    builder.add_line_segments([(Inches(x), Inches(y)) for x, y in points[1:]], close=True)
    shape = builder.convert_to_shape()
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    shape.shadow.inherit = False


def _heat(value: float) -> RGBColor:
    """Dark blue for small probabilities, bright blue for large ones (square root: small values stay visible)."""
    weight = max(0.0, min(1.0, value)) ** 0.5
    return RGBColor(*(round(lo + (hi - lo) * weight) for lo, hi in zip(HEAT_LOW, HEAT_HIGH)))


def _panel(slide, n: dict[str, str], caption: str) -> None:
    """Navy diagonal panel on the right with the P heatmap and the key formulas."""
    _polygon(slide, [(9.75, 0), (13.333, 0), (13.333, 7.5), (8.85, 7.5)], BAR)
    _polygon(slide, [(9.45, 0), (9.6, 0), (8.7, 7.5), (8.55, 7.5)], BLUE)
    add_text(slide, Box(9.9, 0.55, 3.15, 0.7), "π P = π", 30, color=WHITE, font=MATH_FONT, align=PP_ALIGN.RIGHT)
    left, top = 10.55, 2.05
    for j, state in enumerate(STATES):
        add_text(slide, Box(left + j * CELL, top - 0.38, CELL, 0.32), state, 12, bold=True, color=PANEL_TEXT,
                 align=CENTER)
        add_text(slide, Box(left - 0.45, top + j * CELL, 0.4, CELL), state, 12, bold=True, color=PANEL_TEXT,
                 align=CENTER, anchor=MSO_ANCHOR.MIDDLE)
    for i, a in enumerate(STATES):
        for j, b in enumerate(STATES):
            value = n[f"RPNormal{a}{b}"]
            box = Box(left + j * CELL, top + i * CELL, CELL - 0.04, CELL - 0.04)
            cell = slide.shapes.add_shape(1, *(Inches(v) for v in (box.left, box.top, box.width, box.height)))
            cell.fill.solid()
            cell.fill.fore_color.rgb = _heat(float(value))
            cell.line.fill.background()
            cell.shadow.inherit = False
            add_text(slide, box, f"{float(value):.2f}", 11, bold=True, color=WHITE, align=CENTER,
                     anchor=MSO_ANCHOR.MIDDLE)
    add_text(slide, Box(9.7, top + 3 * CELL + 0.1, 3.4, 0.5), caption, 10.5, color=PANEL_TEXT, align=CENTER)
    add_text(slide, Box(9.4, 5.55, 3.65, 0.6), "π(t) = π(0) Pᵗ", 22, color=WHITE, font=MATH_FONT,
             align=PP_ALIGN.RIGHT)


def draw_cover(slide, n: dict[str, str], t: dict[str, Any]) -> None:
    """Draw the cover on an empty slide."""
    _panel(slide, n, t["panel_caption"])
    _polygon(slide, [(0, 0), (13.333, 0), (13.333, 0.1), (0, 0.1)], BAR)
    _polygon(slide, [(0, 7.05), (1.9, 7.05), (1.55, 7.5), (0, 7.5)], BLUE)
    _polygon(slide, [(2.05, 7.05), (2.3, 7.05), (1.95, 7.5), (1.7, 7.5)], BAR)
    width = 5.2
    slide.shapes.add_picture(str(BANNER), Inches(4.7 - width / 2), Inches(0.35), Inches(width),
                             Inches(width * 187 / 950))
    add_text(slide, Box(COLUMN.left, 1.6, COLUMN.width, 0.4), t["kicker"], 15, bold=True, color=BLUE,
             align=CENTER, spacing=400)
    add_text(slide, Box(COLUMN.left, 1.95, COLUMN.width, 0.95), t["title"], 46, bold=True, color=NAVY,
             font=TITLE_FONT, align=CENTER, anchor=MSO_ANCHOR.MIDDLE)
    add_line(slide, 1.9, 3.12, 3.75, 3.12, NAVY, 1)
    add_line(slide, 5.65, 3.12, 7.5, 3.12, NAVY, 1)
    add_text(slide, Box(3.75, 2.9, 1.9, 0.42), "EST-8515", 18, color=NAVY, align=CENTER, anchor=MSO_ANCHOR.MIDDLE)
    add_text(slide, Box(COLUMN.left, 3.33, COLUMN.width, 0.32), t["course"], 11, color=SLATE, align=CENTER)
    add_card(slide, Box(1.0, 3.75, 7.4, 1.05))
    add_text(slide, Box(1.1, 3.8, 7.2, 0.5), t["project"], 22, bold=True, color=INK, font=TITLE_FONT,
             align=CENTER)
    add_text(slide, Box(1.1, 4.3, 7.2, 0.4), t["story"], 13, bold=True, color=BLUE, align=CENTER, spacing=150)
    add_text(slide, Box(COLUMN.left, 4.92, COLUMN.width, 0.35), t["group"], 14, bold=True, color=BLUE,
             align=CENTER)
    add_text(slide, Box(COLUMN.left, 5.22, COLUMN.width, 0.32), t["teacher"], 11.5, color=INK, align=CENTER)
    add_table(slide, Box(2.55, 5.6, 4.3, 1.32), [t["members_header"], *MEMBERS], size=9.5,
              col_widths=(3.0, 1.3), header_fill=NAVY)
    add_text(slide, Box(COLUMN.left, 7.03, COLUMN.width, 0.3), t["date"], 10, color=SLATE, align=CENTER)
