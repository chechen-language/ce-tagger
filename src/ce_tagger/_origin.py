"""Origin check of unknown words by a large model: the questions, the answer file and how answers become a verdict.

Nothing here touches the network; a provider adapter (``ce_tagger.ai``) supplies the function that sends one
request. The procedure is the one the training labels were made with:

1. Origin. Each word goes out with up to three examples, 20 words per request, in two passes whose requests are
   composed differently. A pass answers ce / ru / other / name / nonword / depends, and for "ce" names the root
   (ru, other or native).
2. The two passes are combined by "in doubt, mark": "ru" if either pass says Russian (or a Chechen formation on
   a Russian root), else "other" if either says so, else the answer of the first pass.
3. Initial form. For a word that came out "ru" or "other" the model names the initial form, again in two passes.
   When the dictionaries attest the form named in both passes, the word is a form of a listed word and stays
   Chechen. A form found in one pass only keeps the mark.
"""

import json
import random
import re
import threading
import warnings
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from importlib import resources
from pathlib import Path

from ce_tagger._types import OriginVerdict, WordQuery
from ce_tagger.errors import CheckResponseError

ORIGIN, LEMMA = "origin", "lemma"
PROMPT_VERSION = {ORIGIN: "origin-v1", LEMMA: "lemma-v1"}
PASSES = (1, 2)
WORDS_PER_REQUEST = 20
REPLY_ATTEMPTS = 3
_SEED = 20261127
_ANSWERS = frozenset({"ce", "ru", "other", "name", "nonword", "depends"})
_ROOTS = frozenset({"", "ru", "other"})
_GROUP = {"ru": "ru", "ce+ru": "ru", "other": "other", "ce": "ce", "ce+other": "ce"}
_FENCE = re.compile(r"^```(?:json)?|```$", re.M)

Generate = Callable[[str, str], str]  # (system instruction, request text) -> reply text


class _Stopped(Exception):
    """A request that was not sent because an earlier one failed."""


def system_prompt(question: str) -> str:
    name = f"prompt_{PROMPT_VERSION[question].replace('-', '_')}.txt"
    return resources.files("ce_tagger").joinpath("data", name).read_text(encoding="utf-8")


def _raw(answer: str, root: str) -> str:
    return f"ce+{root}" if answer == "ce" and root else answer


def combine(first: str, second: str) -> str:
    """Verdict of two passes; each argument is a raw answer such as "ru", "ce" or "ce+ru"."""
    groups = (_GROUP.get(first, first), _GROUP.get(second, second))
    if "ru" in groups:
        return "ru"
    if "other" in groups:
        return "other"
    return groups[0]


def normalize_form(form: str) -> str:
    """An initial form as the model wrote it -> the spelling the dictionaries are searched with ('' if unusable)."""
    form = form.strip().lower().replace("Ӏ", "ӏ").replace("i", "ӏ").replace("1", "ӏ")
    return form if form and all(ch.isalpha() or ch == "-" for ch in form) else ""


class AnswerStore:
    """Answers of a large model about words, kept in a JSON Lines file.

    One line per word, question and pass. The file holds words and answers only, never the text they came from.
    A word answered once is not asked again, so a repeated run gives the same result and sends nothing. Lines
    written for another version of a question are ignored. Without a path the answers live in memory.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self.ignored = 0  # lines of another prompt version
        self._origin: dict[str, dict[int, tuple[str, str, str]]] = {}
        self._lemma: dict[str, dict[int, tuple[str, str]]] = {}
        self._lock = threading.Lock()
        if self.path is not None and self.path.exists():
            self._load()

    def _load(self) -> None:
        assert self.path is not None
        lines = self.path.read_text(encoding="utf-8").split("\n")
        for number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                question, word, pass_no = row["question"], row["word"], row["pass"]
                if row["prompt"] != PROMPT_VERSION[question]:
                    self.ignored += 1
                    continue
                if question == ORIGIN:
                    self._put_origin(word, pass_no, row["answer"], row["root"], row["note"])
                else:
                    self._put_lemma(word, pass_no, row["lemma"], row["base"])
            except (ValueError, KeyError, TypeError):
                if number == len(lines):  # a write cut off by a crash; the answer is asked again
                    warnings.warn(f"{self.path}: unfinished last line ignored.", stacklevel=3)
                    continue
                raise ValueError(f"{self.path}, line {number}: not a valid answer record.") from None

    def _put_origin(self, word: str, pass_no: int, answer: str, root: str, note: str) -> None:
        if (not isinstance(word, str) or pass_no not in PASSES or answer not in _ANSWERS or root not in _ROOTS
                or not isinstance(note, str)):
            raise ValueError("invalid origin answer")
        self._origin.setdefault(word, {})[pass_no] = (answer, root, note)

    def _put_lemma(self, word: str, pass_no: int, lemma: str, base: str) -> None:
        if not isinstance(word, str) or pass_no not in PASSES or not isinstance(lemma, str) or not isinstance(base, str):
            raise ValueError("invalid initial-form answer")
        self._lemma.setdefault(word, {})[pass_no] = (lemma, base)

    def _append(self, row: dict[str, object], question: str, model: str) -> None:
        if self.path is None:
            return
        row = {**row, "prompt": PROMPT_VERSION[question], "model": model,
               "date": datetime.now(timezone.utc).strftime("%Y-%m-%d")}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")

    def add_origin(self, word: str, pass_no: int, answer: str, root: str, note: str, model: str) -> None:
        with self._lock:
            self._put_origin(word, pass_no, answer, root, note)
            self._append({"word": word, "question": ORIGIN, "pass": pass_no, "answer": answer, "root": root,
                          "note": note}, ORIGIN, model)

    def add_lemma(self, word: str, pass_no: int, lemma: str, base: str, model: str) -> None:
        with self._lock:
            self._put_lemma(word, pass_no, lemma, base)
            self._append({"word": word, "question": LEMMA, "pass": pass_no, "lemma": lemma, "base": base}, LEMMA, model)

    def __len__(self) -> int:
        return len(self._origin)

    def words(self) -> list[str]:
        return sorted(self._origin)

    def has(self, question: str, word: str, pass_no: int) -> bool:
        return pass_no in (self._origin if question == ORIGIN else self._lemma).get(word, ())

    def origin_answers(self, word: str) -> tuple[str, ...] | None:
        """Raw answer of each pass ("ce+ru" = Chechen formation on a Russian root), or None while a pass is missing."""
        got = self._origin.get(word, {})
        if any(p not in got for p in PASSES):
            return None
        return tuple(_raw(got[p][0], got[p][1]) for p in PASSES)

    def needs_initial_form(self, word: str) -> bool:
        answers = self.origin_answers(word)
        return answers is not None and combine(*answers) in ("ru", "other")

    def initial_forms(self, word: str) -> tuple[tuple[str, str], ...] | None:
        """(initial form, word it is built from) of each pass, as the model wrote them."""
        got = self._lemma.get(word, {})
        if any(p not in got for p in PASSES):
            return None
        return tuple(got[p] for p in PASSES)

    def verdict(self, word: str, listed: Callable[[str], bool]) -> OriginVerdict | None:
        """The verdict on a word, or None while an answer it needs is missing."""
        answers = self.origin_answers(word)
        if answers is None:
            return None
        verdict = combine(*answers)
        if verdict not in ("ru", "other"):
            return OriginVerdict(word, verdict, answers)  # type: ignore[arg-type]
        forms = self.initial_forms(word)
        if forms is None:
            return None
        lemmas = tuple(normalize_form(lemma) for lemma, _ in forms)
        return OriginVerdict(word, verdict, answers, lemmas, all(lemma and listed(lemma) for lemma in lemmas))  # type: ignore[arg-type]


def _parse(reply: str, items: Sequence[WordQuery], question: str) -> list[list[str]] | None:
    """Rows of a reply without the number and the word, or None when the reply does not fit the request."""
    try:
        answers = json.loads(_FENCE.sub("", reply.strip()).strip())["answers"]
    except (ValueError, KeyError, TypeError):
        return None
    width = 5 if question == ORIGIN else 4
    if not isinstance(answers, list) or len(answers) != len(items):
        return None
    rows = []
    for number, (row, item) in enumerate(zip(answers, items, strict=True)):
        if (not isinstance(row, list) or len(row) != width or row[0] != number or row[1] != item.word
                or not all(isinstance(value, str) for value in row[2:])):
            return None
        if question == ORIGIN and (row[2] not in _ANSWERS or row[3] not in _ROOTS):
            return None
        rows.append(row[2:])
    return rows


def _ask(generate: Generate, question: str, items: Sequence[WordQuery], stop: threading.Event) -> list[list[str]]:
    request = json.dumps({"words": [[n, item.word, list(item.examples)] for n, item in enumerate(items)]},
                         ensure_ascii=False)
    system = system_prompt(question)
    try:
        for _ in range(REPLY_ATTEMPTS):
            if stop.is_set():
                raise _Stopped
            rows = _parse(generate(system, request), items, question)
            if rows is not None:
                return rows
        raise CheckResponseError(
            f"The model did not answer every word of a request in the expected form ({REPLY_ATTEMPTS} attempts)."
        )
    except _Stopped:
        raise
    except BaseException:
        stop.set()  # set here, in the worker, so that it does not pick up the next request before the caller reacts
        raise


def _requests(queries: Sequence[WordQuery], store: AnswerStore, question: str) -> list[tuple[int, list[WordQuery]]]:
    jobs = []
    for pass_no in PASSES:
        pending = sorted((q for q in queries if not store.has(question, q.word, pass_no)), key=lambda q: q.word)
        random.Random(f"{_SEED}:{question}:{pass_no}").shuffle(pending)  # each pass groups the words differently
        jobs += [(pass_no, pending[n:n + WORDS_PER_REQUEST]) for n in range(0, len(pending), WORDS_PER_REQUEST)]
    return jobs


def run_check(
    generate: Generate,
    model: str,
    queries: Sequence[WordQuery],
    store: AnswerStore,
    workers: int = 1,
    on_progress: Callable[[int, int], None] | None = None,
) -> int:
    """Ask every answer the store lacks for these words; returns the number of requests answered.

    Answers are written to the store as they arrive. When a request fails, the requests already under way are
    finished and stored, no new one is started, and the error is raised.
    """
    unique = list({q.word: q for q in queries}.values())
    done = 0
    for question in (ORIGIN, LEMMA):
        subset = unique if question == ORIGIN else [q for q in unique if store.needs_initial_form(q.word)]
        jobs = _requests(subset, store, question)
        if not jobs:
            continue
        total, stop = done + len(jobs), threading.Event()
        failure: Exception | None = None
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = {pool.submit(_ask, generate, question, items, stop): (pass_no, items) for pass_no, items in jobs}
            for future in as_completed(futures):
                pass_no, items = futures[future]
                try:
                    rows = future.result()
                except _Stopped:
                    continue
                except Exception as error:  # noqa: BLE001  (raised below, once the requests under way have ended)
                    failure = failure or error
                    stop.set()
                    continue
                for item, row in zip(items, rows, strict=True):
                    if question == ORIGIN:
                        store.add_origin(item.word, pass_no, row[0], row[1], row[2], model)
                    else:
                        store.add_lemma(item.word, pass_no, row[0], row[1], model)
                done += 1
                if on_progress is not None:
                    on_progress(done, total)
        if failure is not None:
            raise failure
    return done
