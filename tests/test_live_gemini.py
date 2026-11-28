"""Explicit live check; never enabled by normal tests or CI.

    GEMINI_API_KEY=... GEMINI_MODEL=... [GEMINI_BASE_URL=...] pytest tests/test_live_gemini.py --run-live

Sends four words with one short example each: two requests, plus two for the initial forms.
"""

import os

import pytest

from ce_tagger import AnswerStore, Tagger

TEXT = (
    "Оццу сарахь шеца гӏоьнчий а балош, вухавеанчу тӏехьожурго хӏинца Рыжий кхоьссира урканаш чохь болчу камере. "
    "Валлахӏ, ва биллахӏ, Васал, хӏокху тӏаьххьарчу деношкахь шун цига хӏотта кхиош ма вац со. "
    "Шайн эшарца, шайн гӏовгӏанца дӏакхечира уьш райцентре."
)


@pytest.mark.live
def test_live_origin_answers_for_known_cases():
    from ce_tagger._origin import run_check
    from ce_tagger._types import WordQuery
    from ce_tagger.ai import GeminiOriginChecker

    queries = [
        WordQuery("урканаш", ("вухавеанчу тӏехьожурго хӏинца Рыжий кхоьссира [[урканаш]] чохь болчу камере.",)),
        WordQuery("биллахӏ", ("Валлахӏ, ва [[биллахӏ]], Васал, хӏокху тӏаьххьарчу деношкахь шун цига хӏотта кхиош ма вац со.",)),
        WordQuery("райцентре", ("Шайн эшарца, шайн гӏовгӏанца дӏакхечира уьш [[райцентре]].",)),
        WordQuery("дӏакхечира", ("Шайн эшарца, шайн гӏовгӏанца [[дӏакхечира]] уьш райцентре.",)),
    ]
    store = AnswerStore()
    tagger = Tagger()
    with GeminiOriginChecker(
        api_key=os.environ["GEMINI_API_KEY"],
        model=os.environ["GEMINI_MODEL"],
        base_url=os.environ.get("GEMINI_BASE_URL") or None,
        thinking_level=os.environ.get("GEMINI_THINKING_LEVEL") or None,
    ) as checker:
        warning = checker.check_connection()
        run_check(checker.generate, checker.model, queries, store)
        print(f"\nconnection check: {warning or 'model found'}; usage: {checker.usage}")
    verdicts = {q.word: store.verdict(q.word, tagger._listed) for q in queries}
    for word, verdict in verdicts.items():
        print(word, verdict.verdict, verdict.answers, verdict.lemmas, verdict.form_of_listed)
    assert verdicts["урканаш"].verdict == "ru" and verdicts["райцентре"].verdict == "ru"
    assert verdicts["биллахӏ"].verdict == "other"
    assert verdicts["дӏакхечира"].verdict == "ce"
    assert [v.not_chechen for v in verdicts.values()] == [True, True, True, False]
