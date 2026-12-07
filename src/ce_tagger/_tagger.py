"""The tagger: the local model decides every word; an optional check asks a large model about unknown ones."""

import gzip
import json
import random
import re
from collections.abc import Callable, Iterable, Sequence
from importlib import resources
from pathlib import Path
from typing import Any

from ce_tagger._model import Scorer
from ce_tagger._normalize import normalize_word
from ce_tagger._origin import AnswerStore
from ce_tagger._types import OriginChecker, OriginVerdict, TagResult, Token, WordQuery
from ce_tagger.errors import ModelFileError

_MODEL_NAME = "ce_ru_tagger"
_MODEL_VERSIONS = (2, 3)
_MODEL_KEYS = ("ce", "ru", "rl", "char_ce", "char_ru", "dict", "w1", "w2", "ws")
_EXAMPLES = 3  # places shown to the large model for one word
_EXAMPLE_SPAN = 14  # tokens on each side of the word
_SPACE = re.compile(r"\s+")

_Row = tuple[int, int, str, float | None]


def _read_model(path: str | Path | None) -> dict[str, Any]:
    try:
        if path is None:
            source = resources.files("ce_tagger").joinpath("data", "ce_ru_tagger.json.gz")
            with source.open("rb") as raw, gzip.open(raw, "rt", encoding="utf-8") as text:
                model = json.load(text)
        else:
            with gzip.open(path, "rt", encoding="utf-8") as text:
                model = json.load(text)
    except (OSError, EOFError, ValueError):
        raise ModelFileError("The model file is missing or is not a gzip-compressed JSON file.") from None
    if not isinstance(model, dict) or model.get("name") != _MODEL_NAME or any(k not in model for k in _MODEL_KEYS):
        raise ModelFileError("The file is not a ce-tagger model.")
    if model.get("version") not in _MODEL_VERSIONS:
        raise ModelFileError(f"Model version {model.get('version')!r} is not supported by this release.")
    return model


class Tagger:
    """Marks the words of a Chechen text that are not Chechen.

    Not Chechen means Russian speech (a reply, a quotation, a title) or a loan the dictionaries do not attest.
    Loans the dictionaries attest, native words and names stay unmarked.

    ``model`` is a model file; the bundled one is used by default. ``threshold`` overrides the probability above
    which a word is marked. ``answers`` is a file (or an ``AnswerStore``) with answers of a large model about
    words: the answers found there are applied without any network call. ``checker`` turns the origin check on:
    words the dictionaries do not attest and the training corpus does not contain are sent to it, each with up to
    three short examples from the text, and its verdict replaces the local model's.
    """

    def __init__(
        self,
        model: str | Path | None = None,
        *,
        threshold: float | None = None,
        answers: AnswerStore | str | Path | None = None,
        checker: OriginChecker | None = None,
    ) -> None:
        self._scorer = Scorer(_read_model(model))
        self.threshold = self._scorer.threshold if threshold is None else threshold
        if isinstance(self.threshold, bool) or not isinstance(self.threshold, (int, float)) or not 0 < self.threshold < 1:
            raise ValueError("threshold must be a number between 0 and 1.")
        if answers is None and checker is not None:
            answers = AnswerStore()
        self.answers = answers if isinstance(answers, AnswerStore) or answers is None else AnswerStore(answers)
        self.checker = checker
        self._last: tuple[list[str], list[list[_Row]]] | None = None  # the texts of the last call, scored

    @property
    def info(self) -> dict[str, Any]:
        """Name, version, date, rule and training data of the loaded model."""
        return dict(self._scorer.meta)

    def attested(self, word: str) -> int:
        """Do the dictionaries know the word: 2 listed, 1 a form of a listed word, 0 no."""
        return self._scorer.dict.level(normalize_word(word))

    def known(self, word: str) -> bool:
        """True when the dictionaries attest the word or the training corpus contains it."""
        word = normalize_word(word)
        return self._scorer.dict.level(word) > 0 or self._scorer.seen(word)

    def ru_reference(self, word: str) -> int:
        """Count of the word in the model's Russian reference list; 0 when it is not there."""
        return self._scorer.ru["counts"].get(normalize_word(word), 0)

    def _score(self, texts: list[str]) -> list[list[_Row]]:
        """Scores of the local model; asking twice about the same texts (list the unknown words, then tag) costs once."""
        if any(not isinstance(text, str) for text in texts):
            raise TypeError("Each text must be a string.")
        if self._last is None or self._last[0] != texts:
            self._last = (texts, [self._scorer.score(text, normalize_word) for text in texts])
        return self._last[1]

    def _listed(self, word: str) -> bool:
        return self._scorer.dict.level(word, use_returned=False) > 0

    def _in_speech(self, words: Sequence[_Row]) -> list[bool]:
        """A marked word next to another marked word: Russian speech, decided in its place by the local model."""
        hot = [row[3] is not None and row[3] > self.threshold for row in words]
        last = len(hot) - 1
        return [hot[k] and ((k > 0 and hot[k - 1]) or (k < last and hot[k + 1])) for k in range(len(hot))]

    def _unknown(self, texts: Sequence[str], scored: Sequence[Sequence[_Row]]) -> dict[str, WordQuery]:
        places: dict[str, list[tuple[int, int]]] = {}
        for doc, rows in enumerate(scored):
            index = [i for i, row in enumerate(rows) if row[2]]
            speech = self._in_speech([rows[i] for i in index])
            for i, inside in zip(index, speech, strict=True):
                word = rows[i][2]
                if not inside and len(word) > 1 and self._scorer.dict.level(word) == 0 and not self._scorer.seen(word):
                    places.setdefault(word, []).append((doc, i))
        queries = {}
        for word in sorted(places):
            found = places[word]
            random.Random(word).shuffle(found)  # the same word in the same text always gets the same examples
            picked: list[tuple[int, int]] = []
            for place in found:  # different texts first
                if len(picked) < _EXAMPLES and all(place[0] != other[0] for other in picked):
                    picked.append(place)
            for place in found:
                if len(picked) < _EXAMPLES and place not in picked:
                    picked.append(place)
            queries[word] = WordQuery(word, tuple(self._example(texts[doc], scored[doc], i) for doc, i in picked))
        return queries

    @staticmethod
    def _example(text: str, rows: Sequence[_Row], i: int) -> str:
        first, last = rows[max(0, i - _EXAMPLE_SPAN)], rows[min(len(rows) - 1, i + _EXAMPLE_SPAN)]
        start, end = rows[i][0], rows[i][1]
        return _SPACE.sub(" ", f"{text[first[0]:start]}[[{text[start:end]}]]{text[end:last[1]]}").strip()

    def unknown_words(self, texts: Iterable[str]) -> list[WordQuery]:
        """The words an enabled check would send for these texts, with their examples.

        These are the words that the dictionaries do not attest, the training corpus does not contain and the
        answer file does not answer yet. Nothing is sent by this method.
        """
        texts = list(texts)
        queries = self._unknown(texts, self._score(texts))
        if self.answers is not None:
            return [q for q in queries.values() if self.answers.verdict(q.word, self._listed) is None]
        return list(queries.values())

    def tag(self, text: str) -> TagResult:
        """Tag one text."""
        return self.tag_many([text])[0]

    def tag_many(
        self, texts: Iterable[str], on_progress: Callable[[int, int], None] | None = None
    ) -> list[TagResult]:
        """Tag several texts as one job: an unknown word is asked once, with examples from different texts.

        ``on_progress(done, total)`` is called after every request of an enabled check.
        """
        texts = list(texts)
        scored = self._score(texts)
        verdicts: dict[str, OriginVerdict] = {}
        if self.answers is not None:
            queries = self._unknown(texts, scored)
            if self.checker is not None:
                pending = [q for q in queries.values() if self.answers.verdict(q.word, self._listed) is None]
                if pending:
                    self.checker.judge(pending, self.answers, self._listed, on_progress)
            for word in queries:
                verdict = self.answers.verdict(word, self._listed)
                if verdict is not None:
                    verdicts[word] = verdict
        return [self._result(text, rows, verdicts) for text, rows in zip(texts, scored, strict=True)]

    def _result(self, text: str, rows: Sequence[_Row], verdicts: dict[str, OriginVerdict]) -> TagResult:
        words = [row for row in rows if row[2]]
        tokens = []
        for (start, end, word, p), inside in zip(words, self._in_speech(words), strict=True):
            assert p is not None
            marked, decided_by = p > self.threshold, "model"
            kind = self._scorer.subtitle(word) if marked else None
            verdict = None if inside else verdicts.get(word)
            if verdict is not None and verdict.not_chechen:
                marked, kind, decided_by = True, verdict.verdict, "ai"
            elif verdict is not None and verdict.chechen:
                marked, kind, decided_by = False, None, "ai"
            attested = self._scorer.dict.level(word)
            formation = marked and kind == "ru" and not inside and self.ru_reference(word) == 0
            tokens.append(Token(start, end, word, p, marked, kind, decided_by, attested, inside,  # type: ignore[arg-type]
                                formation))
        return TagResult(text, tuple(tokens))
