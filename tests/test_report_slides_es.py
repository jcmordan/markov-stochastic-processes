"""Tests for the Spanish deck: same layout as the English deck, Spanish words from slides_text_es."""
from typing import Any

import pytest
from pptx import Presentation

from markov_labor.report import numbers as nb
from markov_labor.report import slides, slides_text_en, slides_text_es

PICTURE = 13  # MSO_SHAPE_TYPE.PICTURE


@pytest.fixture(scope="module")
def decks(tmp_path_factory) -> tuple[Presentation, Presentation]:
    folder = tmp_path_factory.mktemp("decks")
    english = slides.build_slides(folder / "en.pptx")
    spanish = slides.build_slides(folder / "es.pptx", lang="es")
    return Presentation(str(english)), Presentation(str(spanish))


@pytest.fixture(scope="module")
def deck(decks) -> Presentation:
    return decks[1]


def _all_text(slide) -> str:
    return " ".join(shape.text_frame.text for shape in slide.shapes if shape.has_text_frame)


def _table_text(slide) -> str:
    return " ".join(cell.text for shape in slide.shapes if shape.has_table
                    for row in shape.table.rows for cell in row.cells)


def _tag_topics(slide, words: tuple[str, str]) -> set[int]:
    """Topics in the tag at the bottom right ('Temas 8–9' / 'Topics 8–9'), or an empty set."""
    plural, singular = words
    for shape in slide.shapes:
        text = shape.text_frame.text if shape.has_text_frame else ""
        if text.startswith(singular):
            numbers = text.replace(plural, "").replace(singular, "").strip()
            if "–" in numbers:
                first, last = (int(x) for x in numbers.split("–"))
                return set(range(first, last + 1))
            return {int(numbers)}
    return set()


def _shape_of(value: Any) -> Any:
    """The structure of a catalog entry without its words: keys, list lengths and tuple sizes."""
    if isinstance(value, dict):
        return {key: _shape_of(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_shape_of(item) for item in value]
    return type(value).__name__


def test_both_catalogs_have_the_same_structure():
    numbers = nb.build_numbers(nb.load_results())
    english, spanish = slides_text_en.texts(numbers), slides_text_es.texts(numbers)
    assert _shape_of(spanish) == _shape_of(english)
    assert set(english) == {slides.slide_key(make) for make in slides.SLIDES} | {"common"}


def test_same_number_of_slides_as_the_english_deck(decks):
    english, spanish = decks
    assert len(spanish.slides) == len(english.slides) == len(slides.SLIDES)


def test_each_slide_shows_the_same_figures_and_topics(decks):
    english, spanish = decks
    for number, (en, es) in enumerate(zip(english.slides, spanish.slides), start=1):
        en_pictures = [s.image.sha1 for s in en.shapes if s.shape_type == PICTURE]
        es_pictures = [s.image.sha1 for s in es.shapes if s.shape_type == PICTURE]
        assert es_pictures == en_pictures, f"slide {number}: figures differ"
        assert _tag_topics(es, ("Temas", "Tema")) == _tag_topics(en, ("Topics", "Topic")), f"slide {number}"


def test_cover_is_in_spanish_with_teacher_and_every_member(deck):
    cover = deck.slides[0]
    text = _all_text(cover) + " " + _table_text(cover)
    assert "PROYECTO FINAL 1" in text and "Cadenas de Markov" in text
    assert "Rubén Darío Estrella" in text and "Matrícula" in text
    for name, student_id in slides.MEMBERS:
        assert name in text and student_id in text


def test_every_slide_has_speaker_notes(deck):
    for number, slide in enumerate(deck.slides, start=1):
        assert slide.notes_slide.notes_text_frame.text.strip(), f"slide {number} has no notes"


def test_numbers_come_from_results_with_spanish_months(deck):
    numbers = nb.build_numbers(nb.load_results(), lang="es")
    assert numbers["RModelRateNormal"] in _all_text(deck.slides[1])
    data = deck.slides[slides.SLIDES.index(slides.slide_data)]
    assert numbers["RDataFirst"] in _all_text(data)


def test_footer_is_in_spanish(deck):
    assert "Proyecto Final 1" in _all_text(deck.slides[1])


def test_coverage_map_is_in_spanish_and_lists_every_block(deck):
    text = _table_text(deck.slides[slides.SLIDES.index(slides.slide_coverage)])
    assert "Diapositivas" in text
    for block in ("I.", "II.", "III.", "IV.", "V."):
        assert block in text


def test_unknown_language_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="language"):
        slides.build_slides(tmp_path / "x.pptx", lang="fr")
