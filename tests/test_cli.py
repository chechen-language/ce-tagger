"""The command line, in process; the endpoint is a loopback server."""

import csv
import gzip
import json
import re

import pytest
from conftest import CHECHEN, RUSSIAN_SPEECH, UNKNOWN_CE, UNKNOWN_RU, WITH_FORMATION, WITH_FORMULA, WITH_LOAN

from ce_tagger._cli import main

TEXT = f"{RUSSIAN_SPEECH}\n{WITH_LOAN}\nМашенаш некъа йистехьо {UNKNOWN_RU} гӏоьртина севцира.\n" \
       f"Шайн эшарца, шайн {UNKNOWN_CE} гӏовгӏанца дӏакхечира уьш.\n"


def rows(path):
    with open(path, encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source, delimiter="\t"))


@pytest.fixture
def text_file(tmp_path):
    path = tmp_path / "input.txt"
    path.write_text(TEXT, encoding="utf-8")
    return path


def test_local_run_writes_cleaned_text_and_lists(text_file, tmp_path, capsys):
    out, marked, review, unknown = (tmp_path / n for n in ("clean.txt", "marked.tsv", "review.tsv", "unknown.tsv"))
    assert main([str(text_file), "-o", str(out), "--marked", str(marked), "--review", str(review),
                 "--unknown", str(unknown)]) == 0
    cleaned = out.read_text(encoding="utf-8")
    assert len(cleaned) == len(TEXT) and "райцентре" not in cleaned and CHECHEN in cleaned
    listed = rows(marked)
    assert {"товарищ", "делать", "райцентре"} <= {r["word"] for r in listed}
    assert all(r["decided_by"] == "model" and r["kind"] in ("ru", "other") for r in listed)
    loan = next(r for r in listed if r["word"] == "райцентре")
    assert "[[райцентре]]" in loan["context"] and TEXT[int(loan["offset"]):].startswith("райцентре")
    assert {r["word"] for r in rows(unknown)} == {UNKNOWN_RU, UNKNOWN_CE}
    assert f"[[{UNKNOWN_RU}]]" in rows(unknown)[0]["example_1"] + rows(unknown)[1]["example_1"]
    report = capsys.readouterr()
    assert report.out == "" and "marked as not Chechen" in report.err
    assert "2 words are in neither the dictionaries nor the training corpus" in report.err


def test_corpus_json_keeps_its_structure(tmp_path):
    source, out = tmp_path / "corpus.json.gz", tmp_path / "clean.json"
    with gzip.open(source, "wt", encoding="utf-8") as output:
        json.dump([{"id": 7, "text": WITH_LOAN}, {"id": 8, "text": CHECHEN}], output, ensure_ascii=False)
    assert main([str(source), "-o", str(out)]) == 0
    docs = json.loads(out.read_text(encoding="utf-8"))
    assert [d["id"] for d in docs] == [7, 8] and "райцентре" not in docs[0]["text"] and docs[1]["text"] == CHECHEN


def test_keep_other_removes_only_russian(tmp_path):
    source, out = tmp_path / "input.txt", tmp_path / "clean.txt"
    source.write_text(f"{WITH_FORMULA}\n{WITH_LOAN}\n", encoding="utf-8")
    assert main([str(source), "-o", str(out), "--keep-other"]) == 0
    cleaned = out.read_text(encoding="utf-8")
    assert WITH_FORMULA in cleaned and "райцентре" not in cleaned


def test_keep_formations_removes_russian_words_and_passages(tmp_path):
    source, default, kept = tmp_path / "input.txt", tmp_path / "default.txt", tmp_path / "kept.txt"
    source.write_text(f"{WITH_FORMATION}\n{WITH_LOAN}\n{RUSSIAN_SPEECH}\n", encoding="utf-8")
    assert main([str(source), "-o", str(default)]) == 0
    assert main([str(source), "-o", str(kept), "--keep-formations"]) == 0
    removed = default.read_text(encoding="utf-8")
    assert not any(w in removed for w in ("Бандиташ", "райцентре", "начальник"))
    cleaned = kept.read_text(encoding="utf-8")
    assert WITH_FORMATION in cleaned and "райцентре" not in cleaned and "начальник" not in cleaned


def test_keep_list_keeps_listed_words_and_reports_entries_that_matched_nothing(tmp_path, capsys):
    source, out, keep = tmp_path / "input.txt", tmp_path / "clean.txt", tmp_path / "keep.txt"
    source.write_text(f"{WITH_LOAN}\n{RUSSIAN_SPEECH}\n", encoding="utf-8")
    keep.write_text("# approved loans\nРайцентре\n\nначальник\nмаршрутка\n", encoding="utf-8")
    assert main([str(source), "-o", str(out), "--keep-list", str(keep)]) == 0
    cleaned = out.read_text(encoding="utf-8")
    assert "райцентре" in cleaned and "начальник" in cleaned and "Товарищ" not in cleaned
    report = capsys.readouterr().err
    assert "keep list entries that matched no marked word: маршрутка" in report
    with pytest.raises(SystemExit, match="cannot read"):
        main([str(source), "--keep-list", str(tmp_path / "missing.txt")])


def test_words_kept_column_follows_the_keep_options(tmp_path, capsys):
    source, keep = tmp_path / "input.txt", tmp_path / "keep.txt"
    source.write_text(f"{WITH_FORMULA}\n{WITH_FORMATION}\n{WITH_LOAN}\n{RUSSIAN_SPEECH}\n", encoding="utf-8")
    keep.write_text("начальник\n", encoding="utf-8")
    default, kept = tmp_path / "default.tsv", tmp_path / "kept.tsv"
    assert main([str(source), "--words", str(default)]) == 0
    capsys.readouterr()
    out = tmp_path / "clean.txt"
    assert main([str(source), "-o", str(out), "--words", str(kept), "--keep-other", "--keep-formations",
                 "--keep-list", str(keep)]) == 0
    assert all(r["kept"] == "0" for r in rows(default))
    assert [{**r, "kept": "0"} for r in rows(kept)] == rows(default)
    by_word = {r["word"]: r for r in rows(kept)}
    assert (by_word["бандиташ"]["kept"], by_word["начальник"]["kept"]) == ("1", "1")
    assert (by_word["райцентре"]["kept"], by_word["товарищ"]["kept"]) == ("0", "0")
    other = [r for r in rows(kept) if r["kind"] == "other"]
    assert other and all(r["kept"] == str(int(r["single"]) + int(r["passage"])) for r in other)
    cleaned = set(re.findall(r"\w+", out.read_text(encoding="utf-8").lower()))
    assert all((r["word"] in cleaned) == (r["kept"] != "0") for r in rows(kept))
    report = capsys.readouterr().err
    n_other = sum(int(r["kept"]) for r in other)
    assert (f"kept in the cleaned text: --keep-other {len(other)} word(s) ({n_other} occurrence(s)), "
            "--keep-formations 1 word(s) (1 occurrence(s)), --keep-list 1 word(s) (1 occurrence(s))") in report


def test_words_counts_single_and_passage_occurrences(tmp_path):
    source, out, marked = tmp_path / "input.txt", tmp_path / "words.tsv", tmp_path / "marked.tsv"
    source.write_text(
        f"Цо элира: «Товарищ начальник, я не знаю, что делать в райцентре». {WITH_LOAN}\n{WITH_LOAN}\n"
        f"Машенаш некъа йистехьо {UNKNOWN_RU} гӏоьртина севцира.\n", encoding="utf-8")
    assert main([str(source), "--words", str(out), "--marked", str(marked)]) == 0
    listed = rows(out)
    by_word = {r["word"]: r for r in listed}
    assert len(by_word) == len(listed) == len({r["word"] for r in rows(marked)})
    assert [int(r["single"]) for r in listed] == sorted((int(r["single"]) for r in listed), reverse=True)
    loan = by_word["райцентре"]  # once inside the Russian reply, twice alone in a Chechen sentence
    assert listed[0] == loan and (loan["kind"], loan["single"], loan["passage"]) == ("ru", "2", "1")
    assert "уьш [[райцентре]]." in loan["example"] and int(loan["ru_reference"]) > 0
    reply = by_word["начальник"]
    assert (reply["single"], reply["passage"], reply["example"]) == ("0", "1", "") and int(reply["ru_reference"]) > 100
    unknown = by_word[UNKNOWN_RU]
    assert (unknown["single"], unknown["passage"], unknown["ru_reference"]) == ("1", "0", "0")


@pytest.mark.parametrize("content", ['{"text": "x"}', '[{"body": "x"}]', "not json"])
def test_bad_corpus_is_refused(tmp_path, content):
    source = tmp_path / "corpus.json"
    source.write_text(content, encoding="utf-8")
    with pytest.raises(SystemExit, match="cannot read"):
        main([str(source)])


def test_ai_needs_key_and_model(text_file, monkeypatch):
    with pytest.raises(SystemExit, match="GEMINI_API_KEY"):
        main([str(text_file), "--ai"])
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    with pytest.raises(SystemExit, match="model name"):
        main([str(text_file), "--ai"])
    with pytest.raises(SystemExit, match="service root"):
        main([str(text_file), "--ai", "--ai-model", "m", "--ai-base-url", "http://host/v1"])


def test_ai_run_then_offline_rerun_from_the_answer_file(text_file, tmp_path, monkeypatch, capsys, http_stub):
    pytest.importorskip("google.genai")
    stub = http_stub()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "secret-key")
    monkeypatch.setenv("GEMINI_MODEL", "env-model")
    monkeypatch.setenv("GEMINI_BASE_URL", stub.url)
    marked = tmp_path / "marked.tsv"
    assert main([str(text_file), "--ai", "--marked", str(marked)]) == 0
    report = capsys.readouterr().err
    assert "origin check: 2 words to ask" in report and "model env-model" in report
    assert "origin check: 4 requests, 600 tokens" in report and "secret-key" not in report
    posts = stub.posts()
    assert len(posts) == 4 and all("/models/env-model:generateContent" in p["path"] for p in posts)
    by_word = {r["word"]: r for r in rows(marked)}
    assert by_word[UNKNOWN_RU]["decided_by"] == "ai" and UNKNOWN_CE not in by_word
    answers = tmp_path / "ce-tagger-answers.jsonl"
    assert len(answers.read_text(encoding="utf-8").splitlines()) == 6  # 2 words x 2 passes + initial form of one
    # the same result without --ai, from the file alone
    monkeypatch.delenv("GEMINI_API_KEY")
    again = tmp_path / "again.tsv"
    assert main([str(text_file), "--answers", str(answers), "--marked", str(again)]) == 0
    assert rows(again) == rows(marked) and len(stub.posts()) == 4
    assert "decided by the large model's answers: marked 1, cleared 1" in capsys.readouterr().err


def test_ai_failure_exits_1_and_says_how_to_continue(text_file, tmp_path, monkeypatch, capsys, http_stub):
    pytest.importorskip("google.genai")
    stub = http_stub()
    stub.replies.extend([None, (429, {"Retry-After": "7200"}, {"error": {"code": 429, "message": "q", "status": "R"}})])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    out = tmp_path / "clean.txt"
    assert main([str(text_file), "--ai", "--ai-model", "m", "--ai-base-url", stub.url, "--ai-workers", "1",
                 "-o", str(out)]) == 1
    report = capsys.readouterr().err
    assert "asks to wait 7200 s" in report and "run the same command to continue" in report
    assert not out.exists()


def test_rejected_key_stops_before_any_word_is_sent(text_file, tmp_path, monkeypatch, capsys, http_stub):
    pytest.importorskip("google.genai")
    stub = http_stub()
    stub.replies.append((401, {}, {"error": {"code": 401, "message": "no", "status": "UNAUTHENTICATED"}}))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    assert main([str(text_file), "--ai", "--ai-model", "m", "--ai-base-url", stub.url]) == 1
    assert "rejected the API key" in capsys.readouterr().err and stub.posts() == []
