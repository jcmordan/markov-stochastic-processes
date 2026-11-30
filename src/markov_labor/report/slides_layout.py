"""Drawing helpers for the slides (python-pptx): one consistent, simple style.

16:9 slides, white background, serif titles in the cover blue, sans-serif body text,
the same state and period colors as the charts.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

SLIDE_WIDTH = Inches(13.333)
SLIDE_HEIGHT = Inches(7.5)
MARGIN = Inches(0.6)
BLANK_LAYOUT = 6

BLUE = RGBColor(0x2E, 0x3A, 0x8C)
INK = RGBColor(0x19, 0x19, 0x19)
INK_SECONDARY = RGBColor(0x66, 0x66, 0x66)
RULE = RGBColor(0xC2, 0xC2, 0xC2)
STATE_RGB = {"E": RGBColor(0x25, 0x7D, 0xE0), "U": RGBColor(0xF4, 0x72, 0x30), "N": RGBColor(0x00, 0xB8, 0x94)}
PERIOD_RGB = {"normal": RGBColor(0x6A, 0x4C, 0xE2), "covid": RGBColor(0xEC, 0x46, 0x47),
              "recovery": RGBColor(0x00, 0x8A, 0x17)}
TITLE_FONT = "Georgia"
BODY_FONT = "Calibri"
FOOTER_TEXT = "Neural Minds (#5) · EST-8515 · Markov Chains on the US Job Market"


@dataclass(frozen=True)
class Box:
    """A rectangle on the slide, in inches."""

    left: float
    top: float
    width: float
    height: float


CONTENT = Box(0.6, 1.45, 12.13, 5.45)
LEFT_HALF = Box(0.6, 1.45, 5.6, 5.45)
RIGHT_HALF = Box(6.45, 1.45, 6.3, 5.45)
LEFT_THIRD = Box(0.6, 1.45, 4.3, 5.45)
RIGHT_TWO_THIRDS = Box(5.1, 1.45, 7.65, 5.45)


def new_presentation() -> Presentation:
    prs = Presentation()
    prs.slide_width, prs.slide_height = SLIDE_WIDTH, SLIDE_HEIGHT
    return prs


def blank_slide(prs: Presentation):
    return prs.slides.add_slide(prs.slide_layouts[BLANK_LAYOUT])


def _style_run(run, size: float, bold: bool = False, color: RGBColor = INK, font: str = BODY_FONT,
               italic: bool = False) -> None:
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.name = font
    run.font.color.rgb = color


def add_text(slide, box: Box, text: str, size: float = 18, bold: bool = False, color: RGBColor = INK,
             font: str = BODY_FONT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, italic: bool = False):
    """A text box with one or more lines (split on '\\n')."""
    shape = slide.shapes.add_textbox(Inches(box.left), Inches(box.top), Inches(box.width), Inches(box.height))
    frame = shape.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    for k, line in enumerate(text.split("\n")):
        paragraph = frame.paragraphs[0] if k == 0 else frame.add_paragraph()
        paragraph.alignment = align
        _style_run(paragraph.add_run(), size, bold, color, font, italic)
        paragraph.runs[0].text = line
    return shape


def add_title(slide, title: str, tag: str = "") -> None:
    """Slide title at the top, a thin rule under it and an optional topic tag on the right."""
    add_text(slide, Box(0.6, 0.35, 10.3, 0.8), title, size=30, bold=True, color=BLUE, font=TITLE_FONT,
             anchor=MSO_ANCHOR.MIDDLE)
    if tag:
        add_text(slide, Box(10.9, 0.45, 1.85, 0.6), tag, size=14, bold=True, color=INK_SECONDARY,
                 align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
    line = slide.shapes.add_connector(1, Inches(0.6), Inches(1.2), Inches(12.73), Inches(1.2))
    line.line.color.rgb = RULE
    line.line.width = Pt(1)


def add_bullets(slide, box: Box, bullets: Sequence[str], size: float = 20) -> None:
    """Bullet list. A line starting with '  ' is a second-level bullet."""
    shape = slide.shapes.add_textbox(Inches(box.left), Inches(box.top), Inches(box.width), Inches(box.height))
    frame = shape.text_frame
    frame.word_wrap = True
    for k, item in enumerate(bullets):
        sub = item.startswith("  ")
        paragraph = frame.paragraphs[0] if k == 0 else frame.add_paragraph()
        paragraph.space_after = Pt(8 if not sub else 4)
        run = paragraph.add_run()
        run.text = ("– " if sub else "• ") + item.strip()
        _style_run(run, size - (3 if sub else 0), color=INK_SECONDARY if sub else INK)
        if sub:
            paragraph.level = 1


def add_image(slide, path: Path, box: Box) -> None:
    """Place an image inside the box, as large as possible, keeping its shape, centered."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Figure not found: {path}. Run the notebook first.")
    with Image.open(path) as image:
        ratio = image.width / image.height
    width, height = box.width, box.width / ratio
    if height > box.height:
        width, height = box.height * ratio, box.height
    left = box.left + (box.width - width) / 2
    top = box.top + (box.height - height) / 2
    slide.shapes.add_picture(str(path), Inches(left), Inches(top), Inches(width), Inches(height))


def add_big_number(slide, box: Box, value: str, label: str, color: RGBColor = BLUE) -> None:
    """A large number with a short label under it (a 'stat tile')."""
    add_text(slide, Box(box.left, box.top, box.width, box.height * 0.6), value, size=40, bold=True,
             color=color, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.BOTTOM)
    add_text(slide, Box(box.left, box.top + box.height * 0.6, box.width, box.height * 0.4), label,
             size=15, color=INK_SECONDARY, align=PP_ALIGN.CENTER)


def add_color_block(slide, box: Box, color: RGBColor, text: str, text_color: RGBColor = RGBColor(255, 255, 255)):
    """A filled rectangle with centered text (used for diagrams)."""
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(box.left), Inches(box.top),
                                   Inches(box.width), Inches(box.height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.color.rgb = RGBColor(255, 255, 255)
    frame = shape.text_frame
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    paragraph = frame.paragraphs[0]
    paragraph.alignment = PP_ALIGN.CENTER
    _style_run(paragraph.add_run(), 16, bold=True, color=text_color)
    paragraph.runs[0].text = text
    return shape


def add_table(slide, box: Box, rows: Sequence[Sequence[str]], size: float = 14,
              col_widths: Sequence[float] | None = None) -> None:
    """A simple table; the first row is the header."""
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(box.left), Inches(box.top),
                                   Inches(box.width), Inches(box.height))
    table = shape.table
    if col_widths:
        for k, width in enumerate(col_widths):
            table.columns[k].width = Emu(Inches(width))
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            cell = table.cell(i, j)
            cell.text = ""
            run = cell.text_frame.paragraphs[0].add_run()
            run.text = str(value)
            _style_run(run, size, bold=(i == 0), color=RGBColor(255, 255, 255) if i == 0 else INK)
            cell.fill.solid()
            cell.fill.fore_color.rgb = BLUE if i == 0 else (RGBColor(0xF3, 0xF4, 0xFA) if i % 2 else RGBColor(255, 255, 255))


def add_footer(slide, number: int) -> None:
    add_text(slide, Box(0.6, 7.0, 10.0, 0.35), FOOTER_TEXT, size=10, color=INK_SECONDARY)
    add_text(slide, Box(11.73, 7.0, 1.0, 0.35), str(number), size=10, color=INK_SECONDARY, align=PP_ALIGN.RIGHT)


def add_notes(slide, text: str) -> None:
    """Speaker notes (what to say), in simple English."""
    slide.notes_slide.notes_text_frame.text = text.strip()
