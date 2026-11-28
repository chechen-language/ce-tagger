"""Optional AI adapters. Importing the core never imports this package."""

from ce_tagger.ai._gemini import GeminiOriginChecker

__all__ = ["GeminiOriginChecker"]
