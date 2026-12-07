"""Shared fixtures. Default tests may talk to loopback servers only; live checks are an explicit opt-in."""

import ipaddress
import json
import os
import socket
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from ce_tagger import Tagger

# Words no dictionary and no corpus will ever hold: safe "unknown words" whatever model is bundled.
UNKNOWN_RU, UNKNOWN_OTHER, UNKNOWN_CE, UNKNOWN_FORM = "кваркотрон", "мумбаракх", "зумбурбек", "флюгзейгер"
# Short sentences of the training corpus (Bukhia).
CHECHEN = "Машенаш некъа йистехьо гӏоьртина севцира."
WITH_LOAN = "Шайн эшарца, шайн гӏовгӏанца дӏакхечира уьш райцентре."
WITH_FORMULA = "Валлахӏ, ва биллахӏ, Васал, хӏокху тӏаьххьарчу деношкахь шун цига хӏотта кхиош ма вац со."
# A Chechen formation on a Russian root, used alone: no Russian dictionary has "бандиташ".
WITH_FORMATION = "Бандиташ хьуьнах бевлира."
RUSSIAN_SPEECH = "Цо элира: «Товарищ начальник, я не знаю, что с ним делать». Машенаш некъа йистехьо гӏоьртина севцира."


def pytest_addoption(parser):
    parser.addoption("--run-live", action="store_true", help="Send test words to the endpoint set by GEMINI_* variables.")


def pytest_configure(config):
    if config.getoption("run_live") and not (os.environ.get("GEMINI_API_KEY") and os.environ.get("GEMINI_MODEL")):
        raise pytest.UsageError("Live tests require GEMINI_API_KEY and GEMINI_MODEL.")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("run_live"):
        skip = pytest.mark.skip(reason="Use --run-live to explicitly enable requests to a Gemini endpoint.")
        for item in items:
            if "live" in item.keywords:
                item.add_marker(skip)


@pytest.fixture(autouse=True)
def offline_network(request, monkeypatch):
    """Default tests may use loopback servers, but never an external endpoint."""
    if request.config.getoption("run_live"):
        return
    original, original_connect = socket.getaddrinfo, socket.socket.connect

    def check_host(host):
        value = host.decode() if isinstance(host, bytes) else host
        if value in (None, "localhost"):
            return
        try:
            allowed = ipaddress.ip_address(value).is_loopback
        except ValueError:
            allowed = False
        if not allowed:
            raise AssertionError("External network is disabled in offline tests.")

    def local_only(host, *args, **kwargs):
        check_host(host)
        return original(host, *args, **kwargs)

    def connect(sock, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            check_host(address[0])
        return original_connect(sock, address)

    monkeypatch.setattr(socket, "getaddrinfo", local_only)
    monkeypatch.setattr(socket.socket, "connect", connect)


@pytest.fixture(autouse=True)
def clean_environment(request, monkeypatch):
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    if not request.config.getoption("run_live"):
        for name in ("GEMINI_API_KEY", "GEMINI_MODEL", "GEMINI_BASE_URL", "GEMINI_THINKING_LEVEL"):
            monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="session")
def tagger():
    return Tagger()


ORIGIN_OF = {UNKNOWN_RU: ("ru", ""), UNKNOWN_OTHER: ("other", ""), UNKNOWN_CE: ("ce", ""), UNKNOWN_FORM: ("ru", "")}
LEMMA_OF = {UNKNOWN_FORM: ("машен", ""), UNKNOWN_RU: ("кваркотрон", ""), UNKNOWN_OTHER: ("мумбаракх", "")}


def scripted_reply(system, content):
    """A well-formed reply to either question for the words in a request (unlisted words are native)."""
    words = json.loads(content)["words"]
    if '"lemma"' in system:
        rows = [[n, word, *LEMMA_OF.get(word, (word, ""))] for n, word, _ in words]
    else:
        rows = [[n, word, *ORIGIN_OF.get(word, ("ce", "")), ""] for n, word, _ in words]
    return json.dumps({"answers": rows}, ensure_ascii=False)


def gemini_body(text, finish="STOP"):
    return {
        "candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": finish}],
        "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 20, "thoughtsTokenCount": 30,
                          "totalTokenCount": 150},
    }


@pytest.fixture
def http_stub():
    """A loopback server that speaks the Gemini protocol. Planned replies go first, then scripted ones."""
    servers = []

    def create():
        state = SimpleNamespace(requests=[], replies=deque())
        lock = threading.Lock()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, status, headers, result):
                output = result if isinstance(result, bytes) else json.dumps(result).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(output)))
                for key, value in headers.items():
                    self.send_header(key, value)
                self.end_headers()
                self.wfile.write(output)

            def do_GET(self):
                with lock:
                    state.requests.append({"method": "GET", "path": self.path, "headers": dict(self.headers)})
                    planned = state.replies.popleft() if state.replies else None
                if planned is None:
                    planned = (200, {}, {"name": self.path.rsplit("/", 1)[-1]})
                self._send(*planned)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with lock:
                    state.requests.append({"method": "POST", "path": self.path, "headers": dict(self.headers), "body": body})
                    planned = state.replies.popleft() if state.replies else None
                if planned is None:
                    system = body["systemInstruction"]["parts"][0]["text"]
                    content = body["contents"][0]["parts"][0]["text"]
                    planned = (200, {}, gemini_body(scripted_reply(system, content)))
                self._send(*planned)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        state.url = f"http://127.0.0.1:{server.server_port}"
        state.posts = lambda: [r for r in state.requests if r["method"] == "POST"]
        servers.append((server, thread))
        return state

    yield create
    for server, thread in servers:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
