"""Tests for markov_labor.report.paper: the English and Spanish papers stay in step."""
import re
from pathlib import Path

import pytest

from markov_labor.report import PAPER_DIR
from markov_labor.report import paper

LABEL = re.compile(r"\\label\{([^}]+)\}")
FIGURE = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")
MACRO = re.compile(r"\\(R[A-Z][A-Za-z]+)")


def _sections(variant: paper.PaperVariant) -> list[Path]:
    return sorted((PAPER_DIR / variant.sections_dir).glob("*.tex"))


def _found(pattern: re.Pattern, path: Path) -> list[str]:
    return pattern.findall(path.read_text(encoding="utf-8"))


def test_both_languages_are_defined():
    assert set(paper.VARIANTS) == {"en", "es"}
    assert paper.VARIANTS["en"].output != paper.VARIANTS["es"].output


@pytest.mark.parametrize("lang", ["en", "es"])
def test_main_file_reads_its_own_sections_and_numbers(lang):
    variant = paper.VARIANTS[lang]
    main = (PAPER_DIR / variant.main_tex).read_text(encoding="utf-8")
    assert f"\\input{{{variant.numbers_tex.relative_to(PAPER_DIR).as_posix()}}}" in main
    assert f"\\input{{{variant.sections_dir}/01_introduction}}" in main


def test_spanish_sections_mirror_the_english_ones():
    english, spanish = _sections(paper.VARIANTS["en"]), _sections(paper.VARIANTS["es"])
    assert [p.name for p in english] == [p.name for p in spanish]
    for en, es in zip(english, spanish):
        assert _found(LABEL, en) == _found(LABEL, es), f"labels differ in {es.name}"
        assert _found(FIGURE, en) == _found(FIGURE, es), f"figures differ in {es.name}"
        assert set(_found(MACRO, en)) == set(_found(MACRO, es)), f"numbers differ in {es.name}"


def test_write_numbers_uses_the_language(tmp_path: Path, monkeypatch):
    target = tmp_path / "numbers_es.tex"
    monkeypatch.setattr(paper, "VARIANTS", {"es": paper.VARIANTS["es"]._replace(numbers_tex=target)})
    paper.write_numbers("es")
    assert " de " in re.search(r"\\RDataFirst\}\{([^}]+)", target.read_text()).group(1)


def test_unknown_language_is_rejected():
    with pytest.raises(ValueError, match="language"):
        paper.build_paper("fr")
