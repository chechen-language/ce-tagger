"""The real SDK speaks the Gemini protocol to loopback servers, never to a provider."""

import builtins
import json

import pytest
from conftest import UNKNOWN_CE, UNKNOWN_FORM, UNKNOWN_OTHER, UNKNOWN_RU, gemini_body, scripted_reply

from ce_tagger import Tagger
from ce_tagger.errors import CheckAPIError, CheckAuthError, CheckResponseError, MissingAIDependencyError

pytest.importorskip("google.genai")
from ce_tagger.ai import GeminiOriginChecker  # noqa: E402

SECRET = "тайный текст пользователя"
TEXT = (
    f"Машенаш некъа йистехьо {UNKNOWN_RU} гӏоьртина севцира. "
    f"Шайн эшарца, шайн {UNKNOWN_OTHER} гӏовгӏанца дӏакхечира уьш. "
    f"Шайн эшарца, шайн {UNKNOWN_CE} гӏовгӏанца дӏакхечира уьш. "
    f"Машенаш некъа йистехьо {UNKNOWN_FORM} гӏоьртина севцира."
)
REQUEST = json.dumps({"words": [[0, UNKNOWN_RU, [f"{SECRET} [[{UNKNOWN_RU}]]"]]]}, ensure_ascii=False)
ERROR = {"error": {"code": 500, "message": f"boom {SECRET}", "status": "INTERNAL"}}


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr("ce_tagger.ai._gemini.time.sleep", lambda seconds: None)


def checker(stub, **kwargs):
    return GeminiOriginChecker(api_key="test-key", model="test-model", base_url=stub.url, **kwargs)


def good():
    return (200, {}, gemini_body(scripted_reply("origin", REQUEST)))


def test_request_is_native_gemini_protocol(http_stub):
    stub = http_stub()
    with checker(stub) as c:
        reply = c.generate("system text", REQUEST)
    assert json.loads(reply)["answers"] == [[0, UNKNOWN_RU, "ru", "", ""]]
    (request,) = stub.requests
    assert request["path"] == "/v1beta/models/test-model:generateContent"
    assert request["headers"]["x-goog-api-key"] == "test-key"
    body = request["body"]
    assert body["systemInstruction"]["parts"][0]["text"] == "system text"
    assert body["contents"][0]["parts"][0]["text"] == REQUEST
    config = body["generationConfig"]
    assert config["responseMimeType"] == "application/json" and config["candidateCount"] == 1
    assert "thinkingConfig" not in config and "temperature" not in config  # the endpoint's defaults apply
    assert c.usage == {"requests": 1, "prompt_tokens": 100, "thinking_tokens": 30, "output_tokens": 20,
                       "total_tokens": 150}


def test_thinking_level_is_sent_only_when_given(http_stub):
    stub = http_stub()
    with checker(stub, thinking_level="High") as c:
        c.generate("s", REQUEST)
    thinking = stub.requests[0]["body"]["generationConfig"]["thinkingConfig"]
    assert set(thinking) in ({"thinkingLevel"}, {"thinking_level"})  # the SDK's spelling differs between releases
    assert list(thinking.values()) == ["HIGH"]


@pytest.mark.parametrize("status", [429, 500, 503, 408])
def test_rate_limits_and_server_errors_are_retried(http_stub, status):
    stub = http_stub()
    stub.replies.extend([(status, {"Retry-After": "0"}, ERROR), (status, {}, ERROR), good()])
    with checker(stub) as c:
        assert json.loads(c.generate("s", REQUEST))["answers"]
    assert len(stub.requests) == 3


def test_three_failed_attempts_raise_without_leaking_the_text(http_stub):
    stub = http_stub()
    stub.replies.extend([(500, {}, ERROR)] * 3)
    with checker(stub) as c, pytest.raises(CheckAPIError) as caught:
        c.generate("s", REQUEST)
    assert caught.value.status_code == 500 and len(stub.requests) == 3
    assert SECRET not in str(caught.value) and "test-key" not in str(caught.value)
    assert caught.value.__cause__ is None and caught.value.__suppress_context__


def test_invalid_request_is_not_retried(http_stub):
    stub = http_stub()
    stub.replies.append((400, {}, {"error": {"code": 400, "message": "bad", "status": "INVALID_ARGUMENT"}}))
    with checker(stub) as c, pytest.raises(CheckAPIError) as caught:
        c.generate("s", REQUEST)
    assert caught.value.status_code == 400 and len(stub.requests) == 1


@pytest.mark.parametrize("status", [401, 403])
def test_rejected_key(http_stub, status):
    stub = http_stub()
    stub.replies.append((status, {}, {"error": {"code": status, "message": "no", "status": "PERMISSION_DENIED"}}))
    with checker(stub) as c, pytest.raises(CheckAuthError, match="rejected the API key") as caught:
        c.generate("s", REQUEST)
    assert caught.value.status_code == status and len(stub.requests) == 1


def test_a_long_retry_after_is_reported_not_waited(http_stub):
    stub = http_stub()
    stub.replies.append((429, {"Retry-After": "5400"}, ERROR))
    with checker(stub) as c, pytest.raises(CheckAPIError, match="wait longer") as caught:
        c.generate("s", REQUEST)
    assert caught.value.retry_after == 5400 and caught.value.status_code == 429 and len(stub.requests) == 1


def test_redirect_is_refused(http_stub):
    stub, elsewhere = http_stub(), http_stub()
    stub.replies.append((307, {"Location": elsewhere.url + "/v1beta/models/test-model:generateContent"}, {}))
    with checker(stub) as c, pytest.raises(CheckAPIError, match="redirect"):
        c.generate("s", REQUEST)
    assert elsewhere.requests == []


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        (gemini_body("{}", finish="MAX_TOKENS"), "cut off or stopped"),
        (gemini_body("{}", finish="SAFETY"), "cut off or stopped"),
        (gemini_body("   "), "empty reply"),
        ({"candidates": [], "promptFeedback": {"blockReason": "SAFETY"}}, "blocked"),
        ({"candidates": []}, "exactly one candidate"),
        (b"<html>not json</html>", "could not decode"),
    ],
)
def test_unfinished_or_unreadable_replies(http_stub, reply, message):
    stub = http_stub()
    stub.replies.append((200, {}, reply))
    with checker(stub) as c, pytest.raises(CheckResponseError, match=message):
        c.generate("s", REQUEST)


def test_unreachable_endpoint():
    with GeminiOriginChecker("k", "m", "http://127.0.0.1:9", timeout=2) as c:
        with pytest.raises(CheckAPIError, match=r"127\.0\.0\.1:9 failed"):
            c.generate("s", REQUEST)


def test_check_connection(http_stub):
    stub = http_stub()
    with checker(stub) as c:
        assert c.check_connection() is None
        assert stub.requests[0]["path"] == "/v1beta/models/test-model"
        stub.replies.append((404, {}, {"error": {"code": 404, "message": "nope", "status": "NOT_FOUND"}}))
        assert "was not found" in c.check_connection()
        stub.replies.append((501, {}, {"error": {"code": 501, "message": "nope", "status": "UNIMPLEMENTED"}}))
        assert "trying anyway" in c.check_connection()
        stub.replies.append((401, {}, {"error": {"code": 401, "message": "nope", "status": "UNAUTHENTICATED"}}))
        with pytest.raises(CheckAuthError):
            c.check_connection()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"api_key": " "},
        {"model": ""},
        {"base_url": "http://host/v1"},
        {"base_url": "https://host/v1beta/"},
        {"base_url": "https://host/openai"},
        {"base_url": "https://user:pass@host"},
        {"base_url": "ftp://host"},
        {"base_url": "https://host?key=1"},
        {"timeout": 0},
        {"timeout": float("inf")},
        {"thinking_level": "max"},
        {"workers": 0},
    ],
)
def test_configuration_is_validated(kwargs):
    args = {"api_key": "k", "model": "m", **kwargs}
    with pytest.raises(ValueError):
        GeminiOriginChecker(**args)


def test_nothing_is_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "env-key")
    monkeypatch.setenv("GOOGLE_API_KEY", "env-key")
    with pytest.raises(TypeError):
        GeminiOriginChecker()  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="api_key"):
        GeminiOriginChecker(api_key="", model="m")


def test_missing_sdk_gives_an_install_hint(monkeypatch):
    real = builtins.__import__

    def without_sdk(name, *args, **kwargs):
        if name == "google" or name.startswith("google."):
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_sdk)
    with pytest.raises(MissingAIDependencyError, match=r"ce-tagger\[ai\]"):
        GeminiOriginChecker(api_key="k", model="m")


def test_closed_checker_refuses_requests(http_stub):
    c = checker(http_stub())
    c.close()
    c.close()
    with pytest.raises(RuntimeError, match="closed"):
        c.generate("s", REQUEST)


def test_end_to_end_with_the_tagger(http_stub, tmp_path):
    stub = http_stub()
    path = tmp_path / "answers.jsonl"
    with checker(stub, workers=2) as c:
        result = Tagger(answers=path, checker=c).tag(TEXT)
        assert c.usage["requests"] == 4
    by_word = {t.word: (t.marked, t.kind, t.decided_by) for t in result.tokens}
    assert by_word[UNKNOWN_RU] == (True, "ru", "ai") and by_word[UNKNOWN_OTHER] == (True, "other", "ai")
    assert by_word[UNKNOWN_CE] == (False, None, "ai") and by_word[UNKNOWN_FORM] == (False, None, "ai")
    posts = stub.posts()
    assert len(posts) == 4
    systems = [p["body"]["systemInstruction"]["parts"][0]["text"] for p in posts]
    assert sum('"lemma"' in s for s in systems) == 2
    sent = "".join(p["body"]["contents"][0]["parts"][0]["text"] for p in posts)
    assert "[[" + UNKNOWN_RU + "]]" in sent
    # second run: the answer file is enough, the endpoint hears nothing
    with checker(stub) as c:
        assert Tagger(answers=path, checker=c).tag(TEXT) == result
    assert len(stub.posts()) == 4


def test_a_failure_mid_run_keeps_the_answers_and_the_next_run_finishes(http_stub, tmp_path):
    stub = http_stub()
    path = tmp_path / "answers.jsonl"
    # None = answer as scripted; the second request is refused
    stub.replies.extend([None, (400, {}, {"error": {"code": 400, "message": "bad", "status": "X"}})])
    with checker(stub, workers=1) as c, pytest.raises(CheckAPIError):
        Tagger(answers=path, checker=c).tag(TEXT)
    kept = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(kept) == 4 and {row["pass"] for row in kept} == {1}
    with checker(stub) as c:
        result = Tagger(answers=path, checker=c).tag(TEXT)
    assert sum(t.decided_by == "ai" for t in result.tokens) == 4

