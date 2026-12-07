"""Result types of the public API."""

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

if TYPE_CHECKING:
    from ce_tagger._origin import AnswerStore

Kind = Literal["ru", "other"]
DecidedBy = Literal["model", "ai"]
Verdict = Literal["ru", "other", "ce", "name", "nonword", "depends"]
KeptBy = Literal["other", "formations", "list"]


@dataclass(frozen=True, slots=True)
class Token:
    """One word of the text.

    ``text[start:end]`` is the word as written, ``word`` its normalised form. ``p`` is the local model's
    probability that the word is not Chechen. ``kind`` is set for a marked word: "ru" (Russian speech, or a loan
    from or through Russian) or "other" (a loan from another language). ``attested`` tells whether the
    dictionaries know the word: 2 listed, 1 a form of a listed word, 0 no. ``decided_by`` is "ai" when the answer
    of a large model replaced the local model's decision. ``in_passage`` is true for a marked word that stands
    next to another marked word: Russian text, not a single foreign word inside a Chechen sentence.
    ``formation`` is true for a Chechen formation on a Russian root (``бандиташ``): a marked word of kind "ru",
    not in a passage, that the Russian reference list does not contain.
    """

    start: int
    end: int
    word: str
    p: float
    marked: bool
    kind: Kind | None
    decided_by: DecidedBy
    attested: int
    in_passage: bool
    formation: bool = False


@dataclass(frozen=True, slots=True)
class TagResult:
    """The word tokens of one text in source order."""

    text: str
    tokens: tuple[Token, ...]

    @property
    def marked(self) -> tuple[Token, ...]:
        return tuple(t for t in self.tokens if t.marked)

    def cleaned(self, keep_other: bool = False, keep_formations: bool = False,
                keep_words: Collection[str] = ()) -> str:
        """The text with every marked word replaced by spaces, except those `kept_by` keeps; offsets stay the same.

        ``keep_words`` holds normalised forms; their occurrences stay even inside a passage.
        """
        chars = list(self.text)
        for t in self.tokens:
            if t.marked and not kept_by(t, keep_other, keep_formations, keep_words):
                chars[t.start:t.end] = " " * (t.end - t.start)
        return "".join(chars)


def kept_by(token: Token, keep_other: bool = False, keep_formations: bool = False,
            keep_words: Collection[str] = ()) -> KeptBy | None:
    """The keep option that leaves this marked word in the cleaned text ("other", "formations", "list"), or None."""
    if not token.marked:
        return None
    if keep_other and token.kind == "other":
        return "other"
    if keep_formations and token.formation:
        return "formations"
    return "list" if token.word in keep_words else None


@dataclass(frozen=True, slots=True)
class WordQuery:
    """A word the local model has no knowledge of, with up to three places where it stands.

    In each example the word is written in [[double brackets]]. The examples are the only part of the text an
    enabled check sends out.
    """

    word: str
    examples: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class OriginVerdict:
    """What a large model said about a word, two passes combined.

    ``verdict``: "ru" came from or through Russian (also a Chechen formation on a Russian root); "other" came
    from another language; "ce" native, or a Chechen formation on a non-Russian root; "name"; "nonword";
    "depends" (the examples differ). ``answers`` holds the answer of each pass ("ce+ru" = Chechen formation on a
    Russian root). For a "ru"/"other" word ``lemmas`` holds the initial form each pass named, and
    ``form_of_listed`` is true when the dictionaries attest both: the word is then a form of a listed word and
    stays Chechen.
    """

    word: str
    verdict: Verdict
    answers: tuple[str, ...]
    lemmas: tuple[str, ...] = ()
    form_of_listed: bool = False

    @property
    def not_chechen(self) -> bool:
        return self.verdict in ("ru", "other") and not self.form_of_listed

    @property
    def chechen(self) -> bool:
        """The check cleared the word: native, a name, or a form of a listed word."""
        return self.verdict in ("ce", "name") or (self.verdict in ("ru", "other") and self.form_of_listed)


class OriginChecker(Protocol):
    """Asks a large model about words and writes its answers to the store.

    ``ce_tagger.ai.GeminiOriginChecker`` is the bundled one. ``listed(word)`` tells whether the dictionaries
    attest a word; ``on_progress(done, total)`` is called after every request.
    """

    def judge(
        self,
        queries: Sequence[WordQuery],
        store: "AnswerStore",
        listed: Callable[[str], bool],
        on_progress: Callable[[int, int], None] | None = None,
    ) -> None: ...
