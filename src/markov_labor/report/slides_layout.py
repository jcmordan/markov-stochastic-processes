"""Drawing helpers for the slides (python-pptx), in the Neural Minds / UASD house style.

The style copies the group's earlier UASD decks: a navy top bar, the UASD + Master's banner, a thin rule,
a navy title with a one-line takeaway under it, white cards with a colored accent bar, formula "pills",
tinted callouts, a topic tag at the bottom right and a two-part footer. Fonts: Aptos / Aptos Display.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

SLIDE_WIDTH = Inches(13.333)
SLIDE_HEIGHT = Inches(7.5)
BLANK_LAYOUT = 6
BANNER = Path(__file__).parent / "assets" / "uasd_banner.png"

# Palette (from the group's UASD template)
NAVY = RGBColor(0x08, 0x28, 0x5B)        # titles, big numbers
BAR = RGBColor(0x0A, 0x2F, 0x6B)         # top bar, cover panel
BLUE = RGBColor(0x12, 0x57, 0xC7)        # accent 1
TEAL = RGBColor(0x2B, 0x7A, 0x78)        # accent 2
AMBER = RGBColor(0xD9, 0x8A, 0x2B)       # accent 3
RED = RGBColor(0xB5, 0x4A, 0x4A)         # accent 4
INK = RGBColor(0x17, 0x20, 0x33)         # body text
SLATE = RGBColor(0x60, 0x73, 0x8B)       # secondary text
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BACKGROUND = RGBColor(0xF7, 0xFA, 0xFE)
CARD_LINE = RGBColor(0xDC, 0xE7, 0xF4)
RULE = RGBColor(0xD9, 0xE4, 0xF2)
PILL = RGBColor(0xEA, 0xF2, 0xFB)
FORMULA_FILL = RGBColor(0xF4, 0xF8, 0xFD)
FORMULA_LINE = RGBColor(0xD7, 0xE5, 0xF4)
ROW_TINT = RGBColor(0xF3, 0xF7, 0xFC)

# Callout kinds: (fill, border, text color)
CALLOUTS = {
    "info": (PILL, RGBColor(0xD4, 0xE3, 0xF5), NAVY),
    "note": (RGBColor(0xFF, 0xF8, 0xE8), RGBColor(0xF0, 0xD7, 0x9A), RGBColor(0x8A, 0x5A, 0x00)),
    "warn": (RGBColor(0xFF, 0xF4, 0xEF), RGBColor(0xF4, 0xCF, 0xBF), RGBColor(0x9A, 0x3C, 0x28)),
}

# Same colors as the matplotlib figures, so a state or a period looks the same everywhere.
STATE_RGB = {"E": RGBColor(0x25, 0x7D, 0xE0), "U": RGBColor(0xF4, 0x72, 0x30), "N": RGBColor(0x00, 0xB8, 0x94)}
PERIOD_RGB = {"normal": RGBColor(0x6A, 0x4C, 0xE2), "covid": RGBColor(0xEC, 0x46, 0x47),
              "recovery": RGBColor(0x00, 0x8A, 0x17)}

TITLE_FONT = "Aptos Display"
BODY_FONT = "Aptos"
MATH_FONT = "Cambria Math"
CORNER = 0.06  # rounded-rectangle corner size (fraction of the short side)


@dataclass(frozen=True)
class Box:
    """A rectangle on the slide, in inches."""

    left: float
    top: float
    width: float
    height: float


# Content area of a normal slide: under the title + takeaway, above the tag and footer.
CONTENT = Box(0.6, 2.5, 12.13, 4.05)
LEFT_HALF = Box(0.6, 2.5, 5.85, 4.05)
RIGHT_HALF = Box(6.75, 2.5, 5.98, 4.05)
LEFT_THIRD = Box(0.6, 2.5, 4.4, 4.05)
RIGHT_TWO_THIRDS = Box(5.3, 2.5, 7.43, 4.05)


# ---------------------------------------------------------------------------
# Presentation and slide
# ---------------------------------------------------------------------------

def new_presentation() -> Presentation:
    prs = Presentation()
    prs.slide_width, prs.slide_height = SLIDE_WIDTH, SLIDE_HEIGHT
    return prs


def blank_slide(prs: Presentation):
    """A new empty slide with the light house background."""
    slide = prs.slides.add_slide(prs.slide_layouts[BLANK_LAYOUT])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = BACKGROUND
    return slide


def _emu(box: Box) -> tuple[int, int, int, int]:
    return Inches(box.left), Inches(box.top), Inches(box.width), Inches(box.height)


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------

def _style_run(run, size: float, bold: bool = False, color: RGBColor = INK, font: str = BODY_FONT,
               italic: bool = False, spacing: int = 0) -> None:
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.name = font
    run.font.color.rgb = color
    if spacing:
        run._r.get_or_add_rPr().set("spc", str(spacing))  # letter spacing, in 1/100 pt


def add_text(slide, box: Box, text: str, size: float = 14, bold: bool = False, color: RGBColor = INK,
             font: str = BODY_FONT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, italic: bool = False,
             spacing: int = 0, tight: bool = False):
    """A text box with one or more lines (split on '\\n'). tight=True removes the inner margins."""
    shape = slide.shapes.add_textbox(*_emu(box))
    frame = shape.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    if tight:
        frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    for k, line in enumerate(text.split("\n")):
        paragraph = frame.paragraphs[0] if k == 0 else frame.add_paragraph()
        paragraph.alignment = align
        run = paragraph.add_run()
        run.text = line
        _style_run(run, size, bold, color, font, italic, spacing)
    return shape


def _bullet(paragraph, level: int, size: float) -> None:
    """A real hanging bullet ('•' or '–'), so wrapped lines line up with the text."""
    p_pr = paragraph._p.get_or_add_pPr()
    indent = Pt(size * 1.0)
    p_pr.set("marL", str(int(indent * (level + 1) + Pt(level * 6))))
    p_pr.set("indent", str(-int(indent)))
    for tag in ("a:buFont", "a:buChar"):
        old = p_pr.find(qn(tag))
        if old is not None:
            p_pr.remove(old)
    bu_font = p_pr.makeelement(qn("a:buFont"), {"typeface": "Arial"})
    bu_char = p_pr.makeelement(qn("a:buChar"), {"char": "–" if level else "•"})
    p_pr.append(bu_font)
    p_pr.append(bu_char)


def add_bullets(slide, box: Box, bullets: Sequence[str], size: float = 14, color: RGBColor = INK) -> None:
    """Bullet list. A line starting with '  ' is a second-level bullet (smaller, gray)."""
    shape = slide.shapes.add_textbox(*_emu(box))
    frame = shape.text_frame
    frame.word_wrap = True
    for k, item in enumerate(bullets):
        sub = item.startswith("  ")
        paragraph = frame.paragraphs[0] if k == 0 else frame.add_paragraph()
        paragraph.space_after = Pt(5 if not sub else 3)
        _bullet(paragraph, 1 if sub else 0, size)
        run = paragraph.add_run()
        run.text = item.strip()
        _style_run(run, size - (1.5 if sub else 0), color=SLATE if sub else color)


# ---------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------

def _rect(slide, box: Box, fill: RGBColor, line: RGBColor | None = None, rounded: bool = False):
    kind = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(kind, *_emu(box))
    if rounded:
        shape.adjustments[0] = CORNER
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(0.75)
    shape.shadow.inherit = False  # flat, no theme shadow
    return shape


def add_line(slide, x1: float, y1: float, x2: float, y2: float, color: RGBColor = RULE, width: float = 1.0):
    line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    line.line.color.rgb = color
    line.line.width = Pt(width)
    return line


def add_card(slide, box: Box, accent: RGBColor | None = None, accent_side: str = "left",
             fill: RGBColor = WHITE) -> None:
    """A white rounded card with a thin border and an optional colored accent bar (left or top)."""
    _rect(slide, box, fill, CARD_LINE, rounded=True)
    if accent is None:
        return
    bar = Box(box.left, box.top, 0.08, box.height) if accent_side == "left" else \
        Box(box.left, box.top, box.width, 0.09)
    _rect(slide, bar, accent)


def add_kpi(slide, box: Box, label: str, value: str, caption: str = "", accent: RGBColor = BLUE,
            value_size: float = 24) -> None:
    """A key number: card with accent bar, small label, big value and a caption."""
    add_card(slide, box, accent)
    left, inner = box.left + 0.2, box.width - 0.3
    value_height = value_size * 1.25 / 72 + 0.06
    add_text(slide, Box(left, box.top + 0.12, inner, 0.22), label, 10.5, bold=True, color=SLATE, tight=True)
    add_text(slide, Box(left, box.top + 0.36, inner, value_height), value, value_size, bold=True, color=NAVY,
             anchor=MSO_ANCHOR.MIDDLE, tight=True)
    if caption:
        top = box.top + 0.38 + value_height
        add_text(slide, Box(left, top, inner, box.top + box.height - top - 0.04), caption, 9.5, color=SLATE,
                 tight=True)


def add_kpi_row(slide, box: Box, items: Sequence[tuple[str, str, str, RGBColor]], gap: float = 0.18,
                value_size: float = 24) -> None:
    """Several KPI cards side by side, filling the box."""
    width = (box.width - gap * (len(items) - 1)) / len(items)
    for k, (label, value, caption, accent) in enumerate(items):
        add_kpi(slide, Box(box.left + k * (width + gap), box.top, width, box.height), label, value, caption,
                accent, value_size)


def add_formula(slide, box: Box, text: str, size: float = 16) -> None:
    """An equation in a light 'pill'."""
    _rect(slide, box, FORMULA_FILL, FORMULA_LINE, rounded=True)
    add_text(slide, box, text, size, color=NAVY, font=MATH_FONT, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


def add_callout(slide, box: Box, text: str, kind: str = "info", size: float = 13,
                align=PP_ALIGN.CENTER, title: str = "") -> None:
    """A tinted box with a short message: 'info' (blue), 'note' (amber) or 'warn' (red)."""
    fill, border, color = CALLOUTS[kind]
    _rect(slide, box, fill, border, rounded=True)
    inner = Box(box.left + 0.2, box.top + 0.08, box.width - 0.4, box.height - 0.16)
    if title:
        add_text(slide, Box(inner.left, inner.top + 0.04, inner.width, 0.3), title, size - 1.5, bold=True,
                 color=color, align=align)
        inner = Box(inner.left, inner.top + 0.34, inner.width, inner.height - 0.34)
        add_text(slide, inner, text, size - 2, color=INK, align=align)
        return
    add_text(slide, inner, text, size, bold=True, color=color, align=align, anchor=MSO_ANCHOR.MIDDLE)


def add_color_block(slide, box: Box, color: RGBColor, text: str, text_color: RGBColor = WHITE,
                    size: float = 16, rounded: bool = False):
    """A filled rectangle with centered bold text (used for diagrams)."""
    shape = _rect(slide, box, color, rounded=rounded)
    shape.line.color.rgb = WHITE
    frame = shape.text_frame
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    paragraph = frame.paragraphs[0]
    paragraph.alignment = PP_ALIGN.CENTER
    run = paragraph.add_run()
    run.text = text
    _style_run(run, size, bold=True, color=text_color)
    return shape


def add_image(slide, path: Path, box: Box, framed: bool = True) -> None:
    """Place an image inside the box, as large as possible, keeping its shape, centered.

    framed=True puts it on a white card (the figures have a white background).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Figure not found: {path}. Run the notebook first.")
    if framed:
        add_card(slide, box)
        box = Box(box.left + 0.1, box.top + 0.1, box.width - 0.2, box.height - 0.2)
    with Image.open(path) as image:
        ratio = image.width / image.height
    width, height = box.width, box.width / ratio
    if height > box.height:
        width, height = box.height * ratio, box.height
    left = box.left + (box.width - width) / 2
    top = box.top + (box.height - height) / 2
    slide.shapes.add_picture(str(path), Inches(left), Inches(top), Inches(width), Inches(height))


def add_table(slide, box: Box, rows: Sequence[Sequence[str]], size: float = 12,
              col_widths: Sequence[float] | None = None, header_fill: RGBColor = NAVY) -> None:
    """A clean table: navy header, white and light-blue rows."""
    shape = slide.shapes.add_table(len(rows), len(rows[0]), *_emu(box))
    table = shape.table
    if col_widths:
        for k, width in enumerate(col_widths):
            table.columns[k].width = Emu(Inches(width))
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            cell = table.cell(i, j)
            cell.text = ""
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.04)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            run = cell.text_frame.paragraphs[0].add_run()
            run.text = str(value)
            _style_run(run, size, bold=(i == 0), color=WHITE if i == 0 else INK)
            cell.fill.solid()
            cell.fill.fore_color.rgb = header_fill if i == 0 else (ROW_TINT if i % 2 == 0 else WHITE)


# ---------------------------------------------------------------------------
# Page furniture: header, title, tag, footer, notes
# ---------------------------------------------------------------------------

def add_header(slide) -> None:
    """Navy bar at the very top, the UASD + Master's banner and a thin rule under it."""
    _rect(slide, Box(0, 0, 13.333, 0.1), BAR)
    slide.shapes.add_picture(str(BANNER), Inches(0.36), Inches(0.22), Inches(5.5), Inches(1.04))
    add_line(slide, 0.4, 1.43, 12.93, 1.43)


def add_title(slide, title: str, takeaway: str = "") -> None:
    """Header + navy title + a one-line takeaway in gray."""
    add_header(slide)
    add_text(slide, Box(0.56, 1.55, 12.2, 0.6), title, 25, bold=True, color=NAVY, font=TITLE_FONT,
             anchor=MSO_ANCHOR.MIDDLE)
    if takeaway:
        add_text(slide, Box(0.58, 2.1, 12.0, 0.32), takeaway, 12, color=SLATE)


def add_tag(slide, text: str) -> None:
    """The topic tag at the bottom right ('Topics 8–9')."""
    box = Box(10.42, 6.62, 2.35, 0.36)
    _rect(slide, box, PILL, PILL, rounded=True)
    add_text(slide, box, text, 9.5, bold=True, color=BLUE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


def add_footer(slide, number: int, left: str, right: str) -> None:
    add_text(slide, Box(0.45, 7.08, 7.5, 0.3), left, 8, color=SLATE)
    add_text(slide, Box(7.6, 7.08, 5.2, 0.3), right, 8, color=SLATE, align=PP_ALIGN.RIGHT)
    add_text(slide, Box(12.8, 7.08, 0.45, 0.3), str(number), 8, color=SLATE, align=PP_ALIGN.RIGHT)


def add_notes(slide, text: str) -> None:
    """Speaker notes (what to say), in simple words."""
    slide.notes_slide.notes_text_frame.text = text.strip()
