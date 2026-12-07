"""ce-tagger: finds the words of a Chechen text that are not Chechen.

The core has no third-party dependency and makes no network call. The optional origin check through a Gemini
endpoint lives in ``ce_tagger.ai`` and is imported only when asked for.
"""

from ce_tagger._normalize import normalize_word
from ce_tagger._origin import AnswerStore
from ce_tagger._tagger import Tagger
from ce_tagger._types import OriginChecker, OriginVerdict, TagResult, Token, WordQuery

__version__ = "0.3.0"

__all__ = [
    "AnswerStore",
    "OriginChecker",
    "OriginVerdict",
    "TagResult",
    "Tagger",
    "Token",
    "WordQuery",
    "__version__",
    "normalize_word",
]
