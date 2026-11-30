"""Tests for markov_labor.report.slides: the deck builds from outputs/ with cover, notes and figures."""
from pathlib import Path

import pytest
from pptx import Presentation

from markov_labor.report import slides


@pytest.fixture(scope="module")
def deck(tmp_path_factory) -> Presentation:
    path = slides.build_slides(tmp_path_factory.mktemp("deck") / "deck.pptx")
    return Presentation(str(path))


def _all_text(slide) -> str:
    return " ".join(shape.text_frame.text for shape in slide.shapes if shape.has_text_frame)


def _table_text(slide) -> str:
    cells = [cell.text for shape in slide.shapes if shape.has_table
             for row in shape.table.rows for cell in row.cells]
    return " ".join(cells)


def test_one_slide_per_builder(deck):
    assert len(deck.slides) == len(slides.SLIDES)


def test_cover_has_title_teacher_and_every_member(deck):
    cover = deck.slides[0]
    text = _all_text(cover) + " " + _table_text(cover)
    assert "Final Project 1" in text and "Rubén Darío Estrella" in text
    for name, student_id in slides.MEMBERS:
        assert name in text and student_id in text


def test_every_slide_has_speaker_notes(deck):
    for number, slide in enumerate(deck.slides, start=1):
        assert slide.notes_slide.notes_text_frame.text.strip(), f"slide {number} has no notes"


def test_story_slide_uses_numbers_from_results(deck):
    from markov_labor.report import numbers as nb
    numbers = nb.build_numbers(nb.load_results())
    text = _all_text(deck.slides[1])
    assert numbers["RModelRateNormal"] in text and numbers["RAprilActual"] in text


def test_missing_figure_has_a_clear_message(tmp_path: Path):
    from markov_labor.report.slides_layout import CONTENT, add_image, blank_slide, new_presentation
    slide = blank_slide(new_presentation())
    with pytest.raises(FileNotFoundError, match="notebook"):
        add_image(slide, tmp_path / "missing.png", CONTENT)
