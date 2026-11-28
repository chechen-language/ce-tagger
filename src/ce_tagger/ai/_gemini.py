"""Gemini SDK adapter for the origin check. It sends requests; the questions and the verdict live in the core."""

import json
import math
import threading
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import TYPE_CHECKING, Any, NoReturn
from urllib.parse import urlsplit

from ce_tagger._origin import AnswerStore, run_check
from ce_tagger._types import WordQuery
from ce_tagger.errors import CheckAPIError, CheckAuthError, CheckResponseError, MissingAIDependencyError

if TYPE_CHECKING:
    import httpx
    from google import genai
    from google.genai import types

_GOOGLE_API = "https://generativelanguage.googleapis.com"
_THINKING_LEVELS = frozenset({"minimal", "low", "medium", "high", "xhigh"})
_ATTEMPTS = 3  # per request; retries are owned here, the SDK's are off
_MAX_WAIT_S = 60.0  # longest automatic wait before a retry
_CHECK_TIMEOUT_S = 15


def _load_sdk() -> tuple[Any, Any, Any, Any, Any]:
    try:
        import httpx
        from google import genai
        from google.genai import errors, types
        from pydantic import ValidationError
    except ImportError:
        raise MissingAIDependencyError("Install the optional AI support: pip install 'ce-tagger[ai]'.") from None
    return genai, types, errors, httpx, ValidationError


def _reject_redirect(response: "httpx.Response") -> None:
    if 300 <= response.status_code < 400:
        raise CheckAPIError("The endpoint answered with an HTTP redirect.", status_code=response.status_code)


def _retry_after(error: Exception) -> float | None:
    headers = getattr(getattr(error, "response", None), "headers", None) or {}
    value = headers.get("Retry-After")
    if not value:
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        try:
            when = parsedate_to_datetime(value)
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            seconds = (when - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return None
    return max(0.0, seconds) if math.isfinite(seconds) else None


def _validate_base_url(base_url: str) -> str:
    """A Gemini-protocol service root only: no API version, no credentials."""
    parts = urlsplit(base_url)
    if (
        parts.scheme not in ("https", "http")
        or not parts.hostname
        or parts.username
        or parts.password
        or parts.query
        or parts.fragment
        or parts.path.rstrip("/").endswith(("/v1", "/v1beta", "/openai"))
    ):
        raise ValueError("base_url must be an HTTP(S) Gemini service root, without API version or credentials.")
    return base_url.rstrip("/")


class GeminiOriginChecker:
    """Asks a Gemini-protocol endpoint where unknown words come from. Used only when wired into a ``Tagger``.

    ``api_key`` and ``model`` are required; nothing is read from the environment. ``base_url`` is the service
    root of a gateway that speaks the Gemini protocol (not an OpenAI /v1 URL); by default requests go to Google's
    Gemini API. ``timeout`` is in seconds, for each attempt of a request. ``thinking_level`` is sent only when
    given; otherwise the endpoint's default applies. ``workers`` is the number of requests sent in parallel.

    Each request carries 20 words, each with up to three short examples from the text. ``usage`` counts the
    requests and tokens spent since the checker was created.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str | None = None,
        timeout: float = 300,
        *,
        thinking_level: str | None = None,
        workers: int = 4,
    ) -> None:
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("api_key must be explicitly provided.")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be explicitly provided.")
        if thinking_level is not None:
            if not isinstance(thinking_level, str) or thinking_level.strip().lower() not in _THINKING_LEVELS:
                raise ValueError("thinking_level must be minimal, low, medium, high, xhigh, or None.")
            thinking_level = thinking_level.strip().upper()
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a finite positive number of seconds.")
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
            raise ValueError("workers must be a positive integer.")
        self._base_url = _validate_base_url(base_url or _GOOGLE_API)
        self._genai, self._types, self._errors, self._httpx, validation_error = _load_sdk()
        self._api_key = api_key.strip()
        self.model = model.strip()
        self.endpoint = urlsplit(self._base_url).netloc
        self._timeout = timeout
        self._thinking_level = thinking_level
        self._workers = workers
        self._http: httpx.Client | None = None
        self._client: genai.Client | None = None
        self._lock = threading.Lock()
        self._closed = False
        self.usage = {"requests": 0, "prompt_tokens": 0, "thinking_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        self._response_errors = (self._errors.UnknownApiResponseError, validation_error, json.JSONDecodeError)
        self._transport_errors = (self._httpx.TransportError, TimeoutError, ConnectionError)

    def _get_client(self) -> "genai.Client":
        with self._lock:
            if self._closed:
                raise RuntimeError("The checker is closed.")
            if self._client is None:
                # An injected HTTPX client keeps proxy discovery from the environment and refuses redirects.
                self._http = self._httpx.Client(
                    timeout=self._timeout, follow_redirects=False, event_hooks={"response": [_reject_redirect]}
                )
                self._client = self._genai.Client(
                    api_key=self._api_key,
                    enterprise=False,
                    http_options=self._types.HttpOptions(
                        base_url=self._base_url,
                        api_version="v1beta",
                        timeout=max(1, int(self._timeout * 1000)),
                        retry_options=self._types.HttpRetryOptions(attempts=1),
                        httpx_client=self._http,
                    ),
                )
            return self._client

    def _config(self, system: str) -> "types.GenerateContentConfig":
        return self._types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            candidate_count=1,
            thinking_config=(
                self._types.ThinkingConfig(thinking_level=self._thinking_level)
                if self._thinking_level is not None
                else None
            ),
            automatic_function_calling=self._types.AutomaticFunctionCallingConfig(disable=True),
        )

    def _fail(self, error: Exception) -> NoReturn:
        if isinstance(error, CheckAPIError):
            raise error
        if isinstance(error, self._errors.APIError):
            if error.code in (401, 403):
                raise CheckAuthError(
                    f"The endpoint {self.endpoint} rejected the API key (HTTP {error.code}).", status_code=error.code
                ) from None
            raise CheckAPIError(
                f"Request to {self.endpoint} failed (HTTP {error.code}).",
                status_code=error.code,
                retry_after=_retry_after(error),
            ) from None
        if isinstance(error, self._transport_errors):
            raise CheckAPIError(f"Request to {self.endpoint} failed ({type(error).__name__}).") from None
        raise CheckResponseError("The endpoint returned a response the SDK could not decode.") from None

    def _retryable(self, error: Exception) -> bool:
        if isinstance(error, CheckAPIError):
            return False
        if isinstance(error, self._transport_errors):
            return True
        return isinstance(error, self._errors.APIError) and (error.code in (408, 429) or 500 <= error.code < 600)

    def generate(self, system: str, content: str) -> str:
        """Send one request and return the text of a finished reply.

        Transport failures, 408, 429 and 5xx are retried up to three attempts, waiting as Retry-After says; a wait
        longer than a minute is not taken and the error carries ``retry_after``.
        """
        client = self._get_client()
        config = self._config(system)
        for attempt in range(_ATTEMPTS):
            try:
                response = client.models.generate_content(model=self.model, contents=content, config=config)
                break
            except (self._errors.APIError, CheckAPIError, *self._transport_errors, *self._response_errors) as error:
                if attempt == _ATTEMPTS - 1 or not self._retryable(error):
                    self._fail(error)
                wait = _retry_after(error)
                wait = float(2**attempt) if wait is None else wait
                if wait > _MAX_WAIT_S:
                    raise CheckAPIError(
                        f"The endpoint {self.endpoint} asks to wait longer than the automatic limit.",
                        status_code=getattr(error, "code", None),
                        retry_after=wait,
                    ) from None
                time.sleep(wait)
        self._count(response)
        return self._reply_text(response)

    def _count(self, response: Any) -> None:
        usage = getattr(response, "usage_metadata", None)
        with self._lock:
            self.usage["requests"] += 1
            for key, field in (("prompt_tokens", "prompt_token_count"), ("thinking_tokens", "thoughts_token_count"),
                               ("output_tokens", "candidates_token_count"), ("total_tokens", "total_token_count")):
                self.usage[key] += getattr(usage, field, None) or 0

    @staticmethod
    def _reply_text(response: Any) -> str:
        candidates = getattr(response, "candidates", None) or []
        if len(candidates) != 1:
            block = getattr(getattr(response, "prompt_feedback", None), "block_reason", None)
            if block:
                raise CheckResponseError(f"The request was blocked ({getattr(block, 'name', block)}).")
            raise CheckResponseError("The model did not return exactly one candidate.")
        finish = candidates[0].finish_reason
        reason = str(getattr(finish, "name", finish) or "").upper()  # an enum, or any spelling from a gateway
        if reason != "STOP":
            raise CheckResponseError(f"The reply was cut off or stopped ({reason or 'no finish reason'}).")
        try:
            text = response.text
        except ValueError:
            text = None
        if not isinstance(text, str) or not text.strip():
            raise CheckResponseError("The model returned an empty reply.")
        return text

    def judge(
        self,
        queries: Sequence[WordQuery],
        store: AnswerStore,
        listed: Callable[[str], bool],  # noqa: ARG002  (part of the checker interface; the store applies it)
        on_progress: Callable[[int, int], None] | None = None,
    ) -> None:
        """Ask every answer the store lacks for these words and write the answers to the store."""
        run_check(self.generate, self.model, queries, store, self._workers, on_progress)

    def check_connection(self) -> str | None:
        """Ask the endpoint for the configured model before a long run.

        Returns None when the model is there, or a warning when the endpoint is reachable but the lookup was
        inconclusive (some gateways do not implement it). Raises ``CheckAuthError`` when the key is rejected and
        ``CheckAPIError`` when the endpoint cannot be reached.
        """
        client = self._get_client()
        try:
            client.models.get(
                model=self.model,
                config=self._types.GetModelConfig(
                    http_options=self._types.HttpOptions(timeout=_CHECK_TIMEOUT_S * 1000)
                ),
            )
            return None
        except self._errors.APIError as error:
            if error.code in (401, 403):
                self._fail(error)
            if error.code == 404:
                return f"model {self.model!r} was not found on {self.endpoint} (HTTP 404); trying anyway"
            return f"could not check model {self.model!r} on {self.endpoint} (HTTP {error.code}); trying anyway"
        except (CheckAPIError, *self._transport_errors) as error:
            self._fail(error)
        except self._response_errors:
            return f"could not check model {self.model!r} on {self.endpoint} (unreadable answer); trying anyway"

    def close(self) -> None:
        with self._lock:
            self._closed = True
            http, self._http, self._client = self._http, None, None
        if http is not None:
            http.close()

    def __enter__(self) -> "GeminiOriginChecker":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
