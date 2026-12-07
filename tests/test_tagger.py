"""The local model: no network, no third-party package."""

import gzip
import json
import subprocess
import sys

import pytest
from conftest import CHECHEN, RUSSIAN_SPEECH, WITH_FORMATION, WITH_FORMULA, WITH_LOAN

from ce_tagger import Tagger, normalize_word
from ce_tagger._types import kept_by
from ce_tagger.errors import ModelFileError


def marked(result):
    return [t.word for t in result.marked]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Нохчийн", "нохчийн"),
        ("кIант", "кӏант"),  # Latin I
        ("к1ант", "кӏант"),  # digit one
        ("кӀант", "кӏант"),  # capital palochka
        ("кіант", "кӏант"),  # Ukrainian i
        ("1977", ""),
        ("11-чу", ""),
        ("XIV", ""),
        ("цхьа-ши", "цхьа-ши"),
        ("abc", ""),
        ("«Нана»", "нана"),
    ],
)
def test_normalize_word(raw, expected):
    assert normalize_word(raw) == expected


def test_chechen_sentence_stays_unmarked(tagger):
    result = tagger.tag(CHECHEN)
    assert marked(result) == []
    assert result.cleaned() == CHECHEN
    assert [t.word for t in result.tokens] == ["машенаш", "некъа", "йистехьо", "гӏоьртина", "севцира"]
    assert all(t.decided_by == "model" and t.kind is None for t in result.tokens)


def test_attested_loan_is_chechen_and_unattested_loan_is_marked(tagger):
    assert tagger.attested("машен") == 2  # a Russian loan the dictionaries list
    assert tagger.attested("Машенашкахь") == 1  # a form of a listed word, recognised by its ending
    assert tagger.attested("дуьненчохь") == 1  # a form a large model traced back to the listed "дуьне"
    assert tagger.attested("райцентре") == 0
    result = tagger.tag(WITH_LOAN)
    assert marked(result) == ["райцентре"]
    assert result.marked[0].kind == "ru"
    assert result.marked[0].attested == 0


def test_loan_from_another_language_gets_its_own_kind(tagger):
    result = tagger.tag(WITH_FORMULA)
    assert marked(result) == ["валлахӏ", "биллахӏ"]
    assert {t.kind for t in result.marked} == {"other"}
    assert "Валлахӏ" not in result.cleaned() and result.cleaned(keep_other=True) == WITH_FORMULA


def test_chechen_formation_on_a_russian_root_is_flagged(tagger):
    result = tagger.tag(f"{WITH_FORMATION} {WITH_LOAN} {RUSSIAN_SPEECH}")
    assert [t.word for t in result.marked if t.formation] == ["бандиташ"]
    assert tagger.ru_reference("райцентре") > 0  # identical to Russian, so not a formation
    assert "Бандиташ" not in result.cleaned()
    kept = result.cleaned(keep_formations=True)
    assert "Бандиташ" in kept and "райцентре" not in kept and "начальник" not in kept


def test_keep_words_stay_in_the_cleaned_text_passages_included(tagger):
    result = tagger.tag(f"{WITH_LOAN} {RUSSIAN_SPEECH}")
    kept = result.cleaned(keep_words={"райцентре", "начальник"})
    assert "райцентре" in kept and "начальник" in kept and "Товарищ" not in kept
    chechen = next(t for t in result.tokens if not t.marked)
    assert kept_by(chechen, keep_words={chechen.word}) is None


def test_russian_speech_is_marked_and_the_chechen_around_it_is_not(tagger):
    result = tagger.tag(RUSSIAN_SPEECH)
    assert marked(result) == ["товарищ", "начальник", "я", "не", "знаю", "что", "с", "ним", "делать"]
    assert {t.kind for t in result.marked} == {"ru"}
    assert all(t.in_passage for t in result.marked) and not tagger.tag(WITH_LOAN).marked[0].in_passage
    assert tagger.ru_reference("Начальник") > 100 and tagger.ru_reference("урканаш") == 0
    # "начальник", "я" and "с" are listed in the dictionaries: here the place decides, not the word
    assert [t.attested for t in result.marked if t.word in ("начальник", "я", "с")] == [2, 2, 2]


def test_offsets_point_into_the_text_and_cleaning_keeps_them(tagger):
    result = tagger.tag(RUSSIAN_SPEECH)
    for token in result.tokens:
        assert normalize_word(RUSSIAN_SPEECH[token.start:token.end]) == token.word
    cleaned = result.cleaned()
    assert len(cleaned) == len(RUSSIAN_SPEECH)
    assert cleaned.startswith("Цо элира: «") and cleaned.endswith("». " + CHECHEN)
    assert "начальник" not in cleaned and "," in cleaned  # punctuation stays, words go


def test_tag_many_equals_tagging_one_by_one(tagger):
    texts = [CHECHEN, WITH_LOAN, RUSSIAN_SPEECH, ""]
    assert tagger.tag_many(texts) == [tagger.tag(text) for text in texts]
    assert tagger.tag("").tokens == ()


def test_threshold_moves_the_line():
    strict, loose = Tagger(threshold=0.01), Tagger(threshold=0.99)
    assert len(strict.tag(RUSSIAN_SPEECH).marked) >= len(loose.tag(RUSSIAN_SPEECH).marked) > 0
    assert Tagger().threshold == 0.3
    for bad in (0, 1, 1.5, True, "0.3"):
        with pytest.raises(ValueError, match="threshold"):
            Tagger(threshold=bad)


def test_model_info(tagger):
    assert tagger.info["name"] == "ce_ru_tagger"
    assert tagger.info["version"] in (2, 3)


def test_model_file_errors(tmp_path):
    with pytest.raises(ModelFileError, match="missing"):
        Tagger(tmp_path / "absent.json.gz")
    plain = tmp_path / "plain.json.gz"
    plain.write_text("{}", encoding="utf-8")
    with pytest.raises(ModelFileError, match="missing or is not"):
        Tagger(plain)
    other = tmp_path / "other.json.gz"
    with gzip.open(other, "wt", encoding="utf-8") as output:
        json.dump({"name": "something else"}, output)
    with pytest.raises(ModelFileError, match="not a ce-tagger model"):
        Tagger(other)


def test_rejects_non_string_text(tagger):
    with pytest.raises(TypeError):
        tagger.tag_many([b"bytes"])


def test_core_imports_no_third_party_package_and_no_ai_module():
    code = (
        "import sys, ce_tagger; ce_tagger.Tagger().tag('Машенаш некъа йистехьо севцира.');"
        "bad = [m for m in sys.modules if m.split('.')[0] in ('google', 'httpx', 'pydantic', 'ce_tagger.ai')"
        " or m.startswith('ce_tagger.ai')]; print(bad)"
    )
    output = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert output.strip() == "[]"
