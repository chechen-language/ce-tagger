"""The origin check without any network: questions, answer file, verdicts, and how the tagger applies them."""

import json
import threading

import pytest
from conftest import (
    CHECHEN,
    RUSSIAN_SPEECH,
    UNKNOWN_CE,
    UNKNOWN_FORM,
    UNKNOWN_OTHER,
    UNKNOWN_RU,
    WITH_LOAN,
    scripted_reply,
)

from ce_tagger import AnswerStore, Tagger, WordQuery
from ce_tagger._origin import LEMMA, ORIGIN, PROMPT_VERSION, combine, normalize_form, run_check, system_prompt
from ce_tagger.errors import CheckAPIError, CheckResponseError

TEXT = (
    f"Машенаш некъа йистехьо {UNKNOWN_RU} гӏоьртина севцира. "
    f"Шайн эшарца, шайн {UNKNOWN_OTHER} гӏовгӏанца дӏакхечира уьш. "
    f"Шайн эшарца, шайн {UNKNOWN_CE} гӏовгӏанца дӏакхечира уьш. "
    f"Машенаш некъа йистехьо {UNKNOWN_FORM} гӏоьртина севцира."
)


def listed(word):
    return word == "машен"


class Recorder:
    """A stand-in for the function that sends one request."""

    def __init__(self, reply=scripted_reply):
        self.calls, self.reply, self.lock = [], reply, threading.Lock()

    def __call__(self, system, content):
        with self.lock:
            self.calls.append((system, json.loads(content)["words"]))
        return self.reply(system, content)


class FakeChecker:
    def __init__(self, reply=scripted_reply):
        self.generate, self.judged = Recorder(reply), []

    def judge(self, queries, store, listed, on_progress=None):
        self.judged.append([q.word for q in queries])
        run_check(self.generate, "fake-model", queries, store, 1, on_progress)


def queries(n):
    return [WordQuery(f"слово{chr(0x430 + i // 26)}{chr(0x430 + i % 26)}", ("цхьа [[х]] пример",)) for i in range(n)]


# ---------------------------------------------------------------- questions and verdicts

def test_bundled_prompts_are_the_versions_the_labels_were_made_with():
    origin, lemma = system_prompt(ORIGIN), system_prompt(LEMMA)
    assert PROMPT_VERSION == {ORIGIN: "origin-v1", LEMMA: "lemma-v1"}
    assert origin.startswith("Ты лингвист") and '{"answers":[[номер,"слово","ответ","root","note"], ...]}' in origin
    assert '{"answers":[[номер,"слово","lemma","base"], ...]}' in lemma


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ("ce", "ce", "ce"),
        ("ru", "ce", "ru"),  # in doubt, mark
        ("ce", "ru", "ru"),
        ("ce+ru", "ce", "ru"),  # Chechen formation on a Russian root is Russian
        ("ce+other", "ce", "ce"),  # on a root from another language it is Chechen
        ("other", "ce", "other"),
        ("other", "ru", "ru"),
        ("name", "ce", "name"),  # any other split: the first pass
        ("ce", "name", "ce"),
        ("depends", "nonword", "depends"),
    ],
)
def test_two_passes_combine(first, second, expected):
    assert combine(first, second) == expected


def test_normalize_form():
    assert normalize_form(" Урка ") == "урка"
    assert normalize_form("Iелам") == "ӏелам" and normalize_form("1елам") == "ӏелам"
    assert normalize_form("два слова") == "" and normalize_form("") == ""


def test_verdict_needs_both_passes_and_for_a_loan_both_initial_forms():
    store = AnswerStore()
    store.add_origin("урканаш", 1, "ru", "", "", "m")
    assert store.verdict("урканаш", listed) is None
    store.add_origin("урканаш", 2, "ce", "ru", "", "m")
    assert store.needs_initial_form("урканаш") and store.verdict("урканаш", listed) is None
    store.add_lemma("урканаш", 1, "урка", "", "m")
    store.add_lemma("урканаш", 2, "урка", "", "m")
    verdict = store.verdict("урканаш", listed)
    assert (verdict.verdict, verdict.answers, verdict.lemmas) == ("ru", ("ru", "ce+ru"), ("урка", "урка"))
    assert verdict.not_chechen and not verdict.chechen and not verdict.form_of_listed


def test_form_of_a_listed_word_stays_chechen_only_when_both_passes_name_a_listed_form():
    store = AnswerStore()
    for word, forms in (("машенашкахь", ("Машен", "машен")), ("машенца", ("машен", "машина"))):
        for pass_no in (1, 2):
            store.add_origin(word, pass_no, "ru", "", "", "m")
            store.add_lemma(word, pass_no, forms[pass_no - 1], "", "m")
    both, one = store.verdict("машенашкахь", listed), store.verdict("машенца", listed)
    assert both.form_of_listed and both.chechen and not both.not_chechen
    assert not one.form_of_listed and one.not_chechen  # found in one pass only: the mark stays


@pytest.mark.parametrize(("answer", "chechen", "foreign"), [("ce", True, False), ("name", True, False),
                                                           ("nonword", False, False), ("depends", False, False)])
def test_other_verdicts(answer, chechen, foreign):
    store = AnswerStore()
    for pass_no in (1, 2):
        store.add_origin("х", pass_no, answer, "", "", "m")
    verdict = store.verdict("х", listed)
    assert (verdict.chechen, verdict.not_chechen) == (chechen, foreign)
    assert not store.needs_initial_form("х")


# ---------------------------------------------------------------- the answer file

def test_answer_file_round_trip_holds_words_only(tmp_path):
    path = tmp_path / "deep" / "answers.jsonl"
    store = AnswerStore(path)
    run_check(Recorder(), "fake-model", [WordQuery(UNKNOWN_RU, ("секретный [[кваркотрон]] текст",))], store)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [(r["question"], r["pass"]) for r in rows] == [("origin", 1), ("origin", 2), ("lemma", 1), ("lemma", 2)]
    assert all(r["word"] == UNKNOWN_RU and r["model"] == "fake-model" and r["date"] for r in rows)
    assert "секретный" not in path.read_text(encoding="utf-8")
    again = AnswerStore(path)
    assert again.verdict(UNKNOWN_RU, listed) == store.verdict(UNKNOWN_RU, listed)
    assert again.words() == [UNKNOWN_RU] and len(again) == 1


def test_answers_of_another_prompt_version_are_ignored(tmp_path):
    path = tmp_path / "answers.jsonl"
    old = {"word": "х", "question": "origin", "pass": 1, "answer": "ru", "root": "", "note": "", "prompt": "origin-v0"}
    path.write_text(json.dumps(old) + "\n", encoding="utf-8")
    store = AnswerStore(path)
    assert store.ignored == 1 and len(store) == 0


def test_cut_off_last_line_is_dropped_but_a_broken_line_inside_is_an_error(tmp_path):
    good = json.dumps({"word": "х", "question": "origin", "pass": 1, "answer": "ce", "root": "", "note": "",
                       "prompt": "origin-v1"})
    path = tmp_path / "answers.jsonl"
    path.write_text(good + "\n" + good[:30], encoding="utf-8")
    with pytest.warns(UserWarning, match="unfinished last line"):
        assert AnswerStore(path).has(ORIGIN, "х", 1)
    path.write_text(good[:30] + "\n" + good + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        AnswerStore(path)
    path.write_text(good.replace('"ce"', '"maybe"') + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        AnswerStore(path)


# ---------------------------------------------------------------- the procedure

def test_requests_carry_20_words_and_the_two_passes_group_them_differently():
    generate, store, asked = Recorder(), AnswerStore(), queries(45)
    progress = []
    done = run_check(generate, "m", asked, store, on_progress=lambda *a: progress.append(a))
    assert done == 6 and progress == [(n, 6) for n in range(1, 7)]
    sizes = sorted(len(words) for _, words in generate.calls)
    assert sizes == [5, 5, 20, 20, 20, 20]
    groups = [frozenset(w for _, w, _ in words) for _, words in generate.calls if len(words) == 20]
    assert len(set(groups)) == 4  # no request of pass 2 repeats a request of pass 1
    for _, words in generate.calls:
        assert [n for n, _, _ in words] == list(range(len(words)))
        assert all(examples == ["цхьа [[х]] пример"] for _, _, examples in words)
    assert all(store.verdict(q.word, listed).verdict == "ce" for q in asked)
    assert all('"lemma"' not in system for system, _ in generate.calls)  # nothing was marked: no second question


def test_initial_form_is_asked_only_for_marked_words():
    generate, store = Recorder(), AnswerStore()
    asked = [WordQuery(w, ("[[" + w + "]]",)) for w in (UNKNOWN_RU, UNKNOWN_OTHER, UNKNOWN_CE, UNKNOWN_FORM)]
    assert run_check(generate, "m", asked, store) == 4
    lemma_words = [{w for _, w, _ in words} for system, words in generate.calls if '"lemma"' in system]
    assert lemma_words == [{UNKNOWN_RU, UNKNOWN_OTHER, UNKNOWN_FORM}] * 2
    assert store.verdict(UNKNOWN_FORM, listed).form_of_listed
    assert store.verdict(UNKNOWN_RU, listed).not_chechen and store.verdict(UNKNOWN_OTHER, listed).verdict == "other"


def test_a_second_run_asks_nothing_and_an_interrupted_run_asks_only_what_is_missing():
    store, asked = AnswerStore(), queries(30)

    def fail_second_pass(system, content):
        if generate.calls and len(generate.calls) > 2:
            raise CheckAPIError("quota", status_code=429, retry_after=3600)
        return scripted_reply(system, content)

    generate = Recorder(fail_second_pass)
    with pytest.raises(CheckAPIError):
        run_check(generate, "m", asked, store)
    answered = sum(store.has(ORIGIN, q.word, p) for q in asked for p in (1, 2))
    assert answered == 30  # the two requests of the first pass arrived and were kept; nothing was sent after the failure
    assert len(generate.calls) == 3
    resumed = Recorder()
    run_check(resumed, "m", asked, store)
    assert sum(len(words) for _, words in resumed.calls) == 60 - answered
    silent = Recorder()
    assert run_check(silent, "m", asked, store) == 0 and silent.calls == []


@pytest.mark.parametrize(
    "broken",
    [
        "not json",
        '{"answers": []}',
        '{"answers": [[0, "другое", "ce", "", ""]]}',  # the word was not copied
        '{"answers": [[1, "слово", "ce", "", ""]]}',  # wrong number
        '{"answers": [[0, "слово", "maybe", "", ""]]}',  # unknown answer
        '{"answers": [[0, "слово", "ce", "greek", ""]]}',  # unknown root
        '{"answers": [[0, "слово", "ce", ""]]}',  # a field is missing
        '{"answers": [[0, "слово", "ce", "", ""], [1, "ещё", "ce", "", ""]]}',  # an extra word
    ],
)
def test_a_reply_that_does_not_fit_the_request_is_asked_again_then_fails(broken):
    asked = [WordQuery("слово", ("[[слово]]",))]
    replies = iter([broken, "```json\n" + scripted_reply("", json.dumps({"words": [[0, "слово", []]]})) + "\n```"])
    store = AnswerStore()
    with pytest.raises(StopIteration):  # the second, fenced reply was accepted; then the fixture ran out of replies
        run_check(lambda system, content: next(replies), "m", asked, store)
    assert store.has(ORIGIN, "слово", 1) and not store.has(ORIGIN, "слово", 2)
    always = Recorder(lambda system, content: broken)
    with pytest.raises(CheckResponseError, match="3 attempts"):
        run_check(always, "m", asked, AnswerStore())
    assert len(always.calls) == 3


# ---------------------------------------------------------------- the tagger with a checker

def test_without_checker_and_answers_nothing_is_asked(tagger):
    assert {q.word for q in tagger.unknown_words([TEXT])} == {UNKNOWN_RU, UNKNOWN_OTHER, UNKNOWN_CE, UNKNOWN_FORM}
    assert all(t.decided_by == "model" for t in tagger.tag(TEXT).tokens)


def test_only_unknown_words_go_out_each_with_short_examples():
    checker = FakeChecker()
    Tagger(checker=checker).tag_many([TEXT, WITH_LOAN, CHECHEN])
    assert checker.judged == [sorted([UNKNOWN_RU, UNKNOWN_OTHER, UNKNOWN_CE, UNKNOWN_FORM])]
    sent = {word: examples for _, words in checker.generate.calls for _, word, examples in words}
    assert "райцентре" not in sent and "машенаш" not in sent  # known from training / from the dictionaries
    assert sent[UNKNOWN_RU] == [f"Машенаш некъа йистехьо [[{UNKNOWN_RU}]] гӏоьртина севцира. Шайн эшарца, шайн "
                                f"{UNKNOWN_OTHER} гӏовгӏанца дӏакхечира уьш. Шайн эшарца, шайн {UNKNOWN_CE} "
                                f"гӏовгӏанца"]  # 14 tokens on each side, cut at the text's edge


def test_examples_come_from_different_texts_first_and_never_exceed_three():
    texts = [f"Машенаш некъа йистехьо {UNKNOWN_RU} гӏоьртина севцира. Некъа йистехьо {UNKNOWN_RU} севцира."] * 2
    texts += [f"Шайн эшарца {UNKNOWN_RU} дӏакхечира уьш.", f"Уьш {UNKNOWN_RU} дӏакхечира."]
    (query,) = Tagger().unknown_words(texts)
    assert len(query.examples) == 3 and all(e.count("[[") == 1 for e in query.examples)
    assert len(set(query.examples)) == 3
    assert Tagger().unknown_words(texts) == [query]  # the same text always gives the same examples


def test_the_verdict_replaces_the_models_decision_in_both_directions():
    checker = FakeChecker()
    tagger = Tagger(checker=checker)
    by_word = {t.word: t for t in tagger.tag(TEXT).tokens}
    assert (by_word[UNKNOWN_RU].marked, by_word[UNKNOWN_RU].kind, by_word[UNKNOWN_RU].decided_by) == (True, "ru", "ai")
    assert (by_word[UNKNOWN_OTHER].marked, by_word[UNKNOWN_OTHER].kind) == (True, "other")
    assert (by_word[UNKNOWN_CE].marked, by_word[UNKNOWN_CE].kind, by_word[UNKNOWN_CE].decided_by) == (False, None, "ai")
    assert (by_word[UNKNOWN_FORM].marked, by_word[UNKNOWN_FORM].decided_by) == (False, "ai")  # form of "машен"
    assert by_word["машенаш"].decided_by == "model" and not by_word["машенаш"].marked
    # the local model alone leaves the last one unsure and has no reason to clear the native one
    alone = {t.word: t for t in Tagger().tag(TEXT).tokens}
    assert all(t.decided_by == "model" for t in alone.values())
    assert [by_word[w].marked for w in alone] != [alone[w].marked for w in alone]


def test_nonword_and_depends_leave_the_models_decision():
    def reply(system, content):
        words = json.loads(content)["words"]
        return json.dumps({"answers": [[n, w, "depends", "", "по-разному"] for n, w, _ in words]}, ensure_ascii=False)

    with_ai = Tagger(checker=FakeChecker(reply)).tag(TEXT)
    assert with_ai == Tagger().tag(TEXT)


def test_a_word_inside_russian_speech_is_not_sent_and_keeps_the_models_mark():
    text = RUSSIAN_SPEECH.replace("я не знаю", f"я не знаю {UNKNOWN_CE}")
    checker = FakeChecker()
    result = Tagger(checker=checker).tag(text)
    assert checker.judged == []
    token = next(t for t in result.tokens if t.word == UNKNOWN_CE)
    assert token.marked and token.decided_by == "model"


def test_answer_file_is_applied_without_a_checker_and_makes_a_rerun_silent(tmp_path):
    path = tmp_path / "answers.jsonl"
    first = FakeChecker()
    with_ai = Tagger(answers=path, checker=first).tag(TEXT)
    assert len(first.generate.calls) == 4
    offline = Tagger(answers=path)
    assert offline.tag(TEXT) == with_ai and offline.unknown_words([TEXT]) == []
    second = FakeChecker()
    assert Tagger(answers=path, checker=second).tag(TEXT) == with_ai
    assert second.judged == [] and second.generate.calls == []


def test_a_stored_answer_never_overrides_a_word_the_model_knows(tmp_path):
    store = AnswerStore()
    for pass_no in (1, 2):
        store.add_origin("машенаш", pass_no, "ru", "", "", "m")
        store.add_lemma("машенаш", pass_no, "нет", "", "m")
        store.add_origin("райцентре", pass_no, "ce", "", "", "m")
    result = Tagger(answers=store).tag_many([CHECHEN, WITH_LOAN])
    assert [t.word for r in result for t in r.marked] == ["райцентре"]
    assert all(t.decided_by == "model" for r in result for t in r.tokens)


def test_a_failed_check_raises_and_keeps_what_arrived(tmp_path):
    def fail(system, content):
        raise CheckAPIError("Request failed (HTTP 500).", status_code=500)

    path = tmp_path / "answers.jsonl"
    with pytest.raises(CheckAPIError):
        Tagger(answers=path, checker=FakeChecker(fail)).tag(TEXT)
    assert not path.exists() or path.read_text(encoding="utf-8") == ""
