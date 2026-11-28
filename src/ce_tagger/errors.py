"""Public errors. Messages never contain the text being processed."""


class ModelFileError(ValueError):
    """The model file is missing, unreadable or of an unsupported version."""


class MissingAIDependencyError(ImportError):
    """Install ce-tagger[ai] to use the Gemini checker."""


class CheckError(RuntimeError):
    """Base class for failures of an enabled origin check."""


class CheckAPIError(CheckError):
    """A request to the model endpoint failed. Answers received before the failure stay in the cache."""

    def __init__(self, message: str, *, status_code: int | None = None, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


class CheckAuthError(CheckAPIError):
    """The endpoint rejected the API key."""


class CheckResponseError(CheckError):
    """The model reply is blocked, cut off or does not answer every word exactly once."""
