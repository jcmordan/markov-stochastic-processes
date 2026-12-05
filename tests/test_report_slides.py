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
    assert "final project 1" in text.lower() and "Rubén Darío Estrella" in text
    assert "Markov Chains" in text and "EST-8515" in text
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


def _slide_tag(slide) -> str:
    """The topic tag at the top right of a slide ('Topics 8–9', 'Topic 10', ...), or ''."""
    for shape in slide.shapes:
        if shape.has_text_frame and shape.text_frame.text.startswith("Topic"):
            return shape.text_frame.text
    return ""


def _topics_in_tag(tag: str) -> set[int]:
    numbers = tag.replace("Topics", "").replace("Topic", "").strip()
    if "–" in numbers:
        first, last = (int(x) for x in numbers.split("–"))
        return set(range(first, last + 1))
    return {int(numbers)} if numbers else set()


def test_coverage_map_lists_every_topic_in_every_block(deck):
    text = _table_text(deck.slides[slides.SLIDES.index(slides.slide_coverage)])
    for block in ("I.", "II.", "III.", "IV.", "V."):
        assert block in text
    listed = {topic for row in slides.COVERAGE for topic in row.topics}
    assert listed == set(range(1, 21))


def test_coverage_map_slide_numbers_point_to_slides_with_that_topic(deck):
    for row in slides.COVERAGE:
        for number in slides.coverage_slide_numbers(row):
            covered = _topics_in_tag(_slide_tag(deck.slides[number - 1]))
            assert covered & set(row.topics), f"slide {number} does not cover topics {row.topics}"


def test_every_topic_has_a_slide_tag(deck):
    tagged = set().union(*(_topics_in_tag(_slide_tag(s)) for s in deck.slides))
    assert tagged >= set(range(1, 21))


def test_cdf_slide_shows_both_cdf_figures(deck):
    cdf = deck.slides[slides.SLIDES.index(slides.slide_cdf)]
    assert _slide_tag(cdf) == "Topic 10"
    pictures = [shape for shape in cdf.shapes if shape.shape_type == 13]  # MSO_SHAPE_TYPE.PICTURE
    assert len(pictures) == 3  # the UASD banner + the two CDF figures


def test_every_content_slide_has_the_house_header_and_footer(deck):
    """Slides 2+ carry the UASD banner and the footer, like the group's other decks."""
    banner_sha1 = None
    for number, slide in enumerate(deck.slides, start=1):
        pictures = [shape.image.sha1 for shape in slide.shapes if shape.shape_type == 13]
        banner_sha1 = banner_sha1 or pictures[0]
        assert banner_sha1 in pictures, f"slide {number} has no banner"
        if number > 1:
            assert "Neural Minds" in _all_text(slide) and str(number) in _all_text(slide)


def test_missing_figure_has_a_clear_message(tmp_path: Path):
    from markov_labor.report.slides_layout import CONTENT, add_image, blank_slide, new_presentation
    slide = blank_slide(new_presentation())
    with pytest.raises(FileNotFoundError, match="notebook"):
        add_image(slide, tmp_path / "missing.png", CONTENT)
