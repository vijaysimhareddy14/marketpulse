from .base import SentimentScorer, SentimentResult
from .lexicon import LexiconScorer


def get_scorer(name: str = "auto") -> SentimentScorer:
    """Return a scorer by name: 'finbert', 'lexicon', or 'auto'.

    'auto' tries FinBERT and falls back to the lexicon scorer when
    transformers/torch or the model weights are unavailable (e.g. CI, offline).
    """
    if name == "lexicon":
        return LexiconScorer()
    if name in ("finbert", "auto"):
        try:
            from .finbert import FinBertScorer

            return FinBertScorer()
        except Exception as exc:  # ImportError, OSError (no weights), etc.
            if name == "finbert":
                raise
            import logging

            logging.getLogger(__name__).warning("FinBERT unavailable (%s); using lexicon scorer", exc)
            return LexiconScorer()
    raise ValueError(f"unknown scorer: {name}")


__all__ = ["SentimentScorer", "SentimentResult", "LexiconScorer", "get_scorer"]
