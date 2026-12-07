"""Command line.

ce-tagger INPUT [-o FILE] [--keep-other] [--keep-formations] [--keep-list FILE]
          [--marked FILE] [--words FILE] [--review FILE] [--unknown FILE] [--ai ...]
"""

import argparse
import csv
import gzip
import json
import os
import sys
import time
from collections import Counter
from typing import Any

from ce_tagger import AnswerStore, Tagger, __version__, normalize_word
from ce_tagger._origin import WORDS_PER_REQUEST
from ce_tagger._types import KeptBy, kept_by
from ce_tagger.errors import CheckAPIError, CheckError, MissingAIDependencyError, ModelFileError

_REVIEW_FROM = 0.2  # words above this probability and not marked go to the review list
_DEFAULT_ANSWERS = "ce-tagger-answers.jsonl"
_HEAD = ["doc", "offset", "word", "p_not_chechen", "kind", "decided_by", "in_dictionaries_0_1_2", "context"]
_WORDS_HEAD = ["word", "kind", "single", "passage", "ru_reference", "kept", "example"]
_DESCRIPTION = """Mark the words of a Chechen text that are not Chechen: Russian speech and loans the dictionaries
do not attest. Runs locally. With --ai, words the model has no knowledge of are sent to a Gemini endpoint."""
_EPILOG = """INPUT is a text file, or a .json / .json.gz corpus: a list of objects with a "text" field.
--ai reads the key from the GEMINI_API_KEY environment variable; GEMINI_MODEL, GEMINI_BASE_URL and
GEMINI_THINKING_LEVEL are used when the matching option is not given."""


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="ce-tagger", description=_DESCRIPTION, epilog=_EPILOG)
    ap.add_argument("input", help="text file, .json/.json.gz corpus, or - for standard input")
    out = ap.add_argument_group("output files (each option takes a file name and writes that file)")
    out.add_argument("-o", "--output", metavar="FILE", help="the cleaned text: marked words replaced by spaces")
    out.add_argument("--keep-other", action="store_true",
                     help="leave marked words of kind 'other' in the cleaned text; the lists still have them")
    out.add_argument("--keep-formations", action="store_true",
                     help="leave Chechen formations on a Russian root (бандиташ) in the cleaned text: kind 'ru', "
                     "used alone, not in the Russian reference list")
    out.add_argument("--keep-list", metavar="FILE",
                     help="leave every occurrence of these words in the cleaned text, passages included: "
                     "UTF-8, one word per line, # starts a comment")
    out.add_argument("--marked", metavar="FILE", help="the marked words: probability, kind, who decided, context")
    out.add_argument("--words", metavar="FILE",
                     help="every different marked word: how often it stands alone (single) or beside another "
                          "marked word (passage), its count in the Russian reference, an example")
    out.add_argument("--review", metavar="FILE",
                     help=f"words kept, but the model was unsure ({_REVIEW_FROM} < P <= threshold)")
    out.add_argument("--unknown", metavar="FILE",
                     help="words --ai would ask about, with the examples it would send")
    ap.add_argument("--model", metavar="FILE", help="model file (default: the bundled model)")
    ap.add_argument("--threshold", type=float, metavar="P", help="mark words with probability above P (default: the model's)")
    ap.add_argument("--answers", metavar="FILE",
                    help=f"file with a large model's answers about words; applied when it exists, extended by --ai "
                         f"(default with --ai: {_DEFAULT_ANSWERS})")
    ai = ap.add_argument_group("origin check by a large model (off by default; sends examples from the text)")
    ai.add_argument("--ai", action="store_true", help="ask a Gemini endpoint about words the model has no knowledge of")
    ai.add_argument("--ai-model", metavar="NAME", help="model name served by the endpoint")
    ai.add_argument("--ai-base-url", metavar="URL", help="service root of a Gemini-protocol gateway (default: Google's API)")
    ai.add_argument("--ai-thinking", metavar="LEVEL", help="minimal, low, medium, high or xhigh (default: the endpoint's)")
    ai.add_argument("--ai-workers", type=int, default=4, metavar="N", help="requests sent in parallel (default: 4)")
    ap.add_argument("--version", action="version", version=f"ce-tagger {__version__}")
    return ap


def _read(path: str) -> tuple[list[dict[str, Any]], bool]:
    if path == "-":
        return [{"text": sys.stdin.read()}], False
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as source:
        raw = source.read()
    if not path.endswith((".json", ".json.gz")):
        return [{"text": raw}], False
    docs = json.loads(raw)
    if not isinstance(docs, list) or any(not isinstance(d, dict) or not isinstance(d.get("text"), str) for d in docs):
        raise ValueError('a JSON corpus must be a list of objects with a "text" string')
    return docs, True


def _read_keep_list(path: str) -> set[str]:
    with open(path, encoding="utf-8") as source:
        return {word for line in source if (word := normalize_word(line.partition("#")[0].strip()))}


def _context(text: str, start: int, end: int) -> str:
    return " ".join(f"{text[max(0, start - 40):start]}[[{text[start:end]}]]{text[end:end + 40]}".split())


def _write_tsv(path: str, rows: list[list[Any]], head: list[str]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, delimiter="\t", lineterminator="\n")
        writer.writerow(head)
        writer.writerows(rows)


def _say(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _checker(args: argparse.Namespace) -> Any:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    model = (args.ai_model or os.environ.get("GEMINI_MODEL", "")).strip()
    if not key:
        raise SystemExit("ce-tagger: --ai needs the API key in the GEMINI_API_KEY environment variable.")
    if not model:
        raise SystemExit("ce-tagger: --ai needs a model name: --ai-model NAME or the GEMINI_MODEL environment variable.")
    from ce_tagger.ai import GeminiOriginChecker

    try:
        return GeminiOriginChecker(
            api_key=key,
            model=model,
            base_url=args.ai_base_url or os.environ.get("GEMINI_BASE_URL") or None,
            thinking_level=args.ai_thinking or os.environ.get("GEMINI_THINKING_LEVEL") or None,
            workers=args.ai_workers,
        )
    except (ValueError, MissingAIDependencyError) as error:
        raise SystemExit(f"ce-tagger: {error}") from None


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    started = time.perf_counter()
    try:
        docs, is_corpus = _read(args.input)
    except (OSError, ValueError) as error:
        raise SystemExit(f"ce-tagger: cannot read {args.input}: {error}") from None
    try:
        keep_words = _read_keep_list(args.keep_list) if args.keep_list else set()
    except (OSError, ValueError) as error:
        raise SystemExit(f"ce-tagger: cannot read {args.keep_list}: {error}") from None
    answers_path = args.answers or (_DEFAULT_ANSWERS if args.ai else None)
    checker = _checker(args) if args.ai else None
    try:
        answers = AnswerStore(answers_path) if answers_path else None
        tagger = Tagger(args.model, threshold=args.threshold, answers=answers, checker=checker)
    except (ModelFileError, ValueError) as error:
        raise SystemExit(f"ce-tagger: {error}") from None
    texts = [d["text"] for d in docs]
    loaded = time.perf_counter()

    unknown = tagger.unknown_words(texts)
    if args.unknown:
        _write_tsv(args.unknown, [[q.word, *q.examples] for q in unknown], ["word", "example_1", "example_2", "example_3"])
    if checker is not None and unknown:
        requests = 2 * -(-len(unknown) // WORDS_PER_REQUEST)
        _say(f"origin check: {len(unknown)} words to ask, {requests} requests or more, to {checker.endpoint} "
             f"(model {checker.model}); answers go to {answers_path}")
        try:
            warning = checker.check_connection()
        except CheckError as error:
            _say(f"ce-tagger: {error}")
            return 1
        if warning:
            _say(f"origin check: {warning}")

    def progress(done: int, total: int) -> None:
        _say(f"origin check: request {done}/{total} answered")

    try:
        results = tagger.tag_many(texts, on_progress=progress)
    except CheckError as error:
        _say(f"ce-tagger: {error}")
        if isinstance(error, CheckAPIError) and error.retry_after:
            _say(f"ce-tagger: the endpoint asks to wait {error.retry_after:.0f} s.")
        _say(f"ce-tagger: the answers received so far are kept in {answers_path}; run the same command to continue.")
        return 1
    finally:
        if checker is not None:
            checker.close()
    tagged = time.perf_counter()

    marked, review = [], []
    words = {"ru": Counter(), "other": Counter()}
    single, passage, kept, example = Counter(), Counter(), Counter(), {}
    kept_by_option: dict[KeptBy, Counter] = {"other": Counter(), "formations": Counter(), "list": Counter()}
    n_tokens = by_ai = cleared = 0
    for number, (doc, result) in enumerate(zip(docs, results, strict=True)):
        n_tokens += len(result.tokens)
        for t in result.tokens:
            cleared += t.decided_by == "ai" and not t.marked
            if not t.marked and not (t.decided_by == "model" and _REVIEW_FROM < t.p <= tagger.threshold):
                continue
            row = [number, t.start, t.word, round(t.p, 3), t.kind or "", t.decided_by, t.attested,
                   _context(result.text, t.start, t.end)]
            if t.marked:
                marked.append(row)
                words[t.kind][t.word] += 1  # type: ignore[index]
                by_ai += t.decided_by == "ai"
                if option := kept_by(t, args.keep_other, args.keep_formations, keep_words):
                    kept[t.word] += 1
                    kept_by_option[option][t.word] += 1
                if t.in_passage:
                    passage[t.word] += 1
                else:
                    single[t.word] += 1
                    example.setdefault(t.word, row[-1])
            else:
                review.append(row)
        doc["text"] = result.cleaned(args.keep_other, args.keep_formations, keep_words)
    if args.output:
        opener = gzip.open if args.output.endswith(".gz") else open
        with opener(args.output, "wt", encoding="utf-8") as output:
            output.write(json.dumps(docs, ensure_ascii=False) if is_corpus else docs[0]["text"])
    if args.marked:
        _write_tsv(args.marked, marked, _HEAD)
    if args.words:
        kind_of = {word: kind for kind in ("other", "ru") for word in words[kind]}
        _write_tsv(args.words, [[w, kind_of[w], single[w], passage[w], tagger.ru_reference(w), kept[w],
                                 example.get(w, "")]
                                for w in sorted(kind_of, key=lambda w: (-single[w], -passage[w], w))], _WORDS_HEAD)
    if args.review:
        _write_tsv(args.review, review, _HEAD)

    seconds = max(1e-9, tagged - loaded)
    _say(f"{len(docs)} text(s), {n_tokens} words; model loaded in {loaded - started:.1f} s, tagged in {seconds:.1f} s")
    share = 100 * len(marked) / max(1, n_tokens)
    _say(f"marked as not Chechen: {len(marked)} words ({share:.2f}%): ru {sum(words['ru'].values())} "
         f"({len(words['ru'])} different), other {sum(words['other'].values())} ({len(words['other'])} different); "
         f"for review: {len(review)}")
    if answers is not None:
        left = len(tagger.unknown_words(texts)) if checker is None else 0
        _say(f"decided by the large model's answers: marked {by_ai}, cleared {cleared}"
             + (f"; still unknown: {left} words" if left else ""))
    elif unknown:
        _say(f"{len(unknown)} words are in neither the dictionaries nor the training corpus; the model judged them by "
             f"their letters and neighbours. --ai asks a large model about them.")
    if checker is not None:
        usage = checker.usage
        _say(f"origin check: {usage['requests']} requests, {usage['total_tokens']} tokens")
    for kind in ("ru", "other"):
        if words[kind]:
            _say(f"most frequent {kind}: " + ", ".join(f"{w} ({c})" for w, c in words[kind].most_common(20)))
    in_use = {"other": args.keep_other, "formations": args.keep_formations, "list": args.keep_list}
    used = [(f"--keep-{option}", counts) for option, counts in kept_by_option.items() if in_use[option]]
    if used:
        _say("kept in the cleaned text: " + ", ".join(
            f"{flag} {len(counts)} word(s) ({sum(counts.values())} occurrence(s))" for flag, counts in used))
    unmatched = sorted(keep_words - words["ru"].keys() - words["other"].keys())
    if unmatched:
        _say("keep list entries that matched no marked word: " + ", ".join(unmatched))
    return 0


if __name__ == "__main__":
    sys.exit(main())
