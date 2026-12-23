"""Dependency-free finance sentiment baseline.

A small hand-built finance lexicon with negation and intensity handling.
It is the fallback when FinBERT is not installed (CI, offline demos) and a
baseline to compare FinBERT against.
"""
from __future__ import annotations

import math
import re

from .base import SentimentResult, SentimentScorer

POSITIVE = {
    "beat": 1.5, "beats": 1.5, "surge": 1.5, "surges": 1.5, "soar": 1.5, "soars": 1.5,
    "record": 1.0, "rises": 1.0, "rise": 1.0, "gain": 1.0, "gains": 1.0, "jumps": 1.2,
    "jump": 1.2, "growth": 1.0, "grows": 1.0, "profit": 0.6, "upgrade": 1.5,
    "upgrades": 1.5, "outperform": 1.2, "strong": 1.0, "robust": 1.0, "expands": 0.8,
    "expansion": 0.8, "wins": 1.0, "win": 1.0, "approval": 1.0, "approves": 1.0,
    "dividend": 0.6, "buyback": 1.0, "rally": 1.2, "rallies": 1.2, "boost": 1.0,
    "boosts": 1.0, "raises": 0.8, "higher": 0.6, "improves": 1.0, "recovery": 0.8,
    "order": 0.4, "orders": 0.4, "partnership": 0.6, "acquires": 0.4, "climbs": 1.0,
}
NEGATIVE = {
    "miss": 1.5, "misses": 1.5, "plunge": 1.8, "plunges": 1.8, "slump": 1.5,
    "slumps": 1.5, "drops": 1.0, "drop": 1.0, "falls": 1.0, "fall": 1.0, "loss": 1.2,
    "losses": 1.2, "decline": 1.0, "declines": 1.0, "downgrade": 1.5, "downgrades": 1.5,
    "cut": 1.0, "cuts": 1.0, "weak": 1.0, "probe": 1.5, "penalty": 1.5, "fine": 0.8,
    "fraud": 2.0, "default": 2.0, "lawsuit": 1.2, "resigns": 1.0, "layoffs": 1.0,
    "lower": 0.6, "slowdown": 1.0, "concerns": 0.8, "warning": 1.0, "warns": 1.0,
    "headwinds": 1.0, "pressure": 0.6, "delay": 0.8, "delays": 0.8, "raid": 1.5,
    "selloff": 1.5, "sinks": 1.2, "tumbles": 1.5, "slips": 0.8, "ban": 1.2,
}
NEGATORS = {"not", "no", "never", "without", "fails", "failed", "despite"}
INTENSIFIERS = {"sharply": 1.5, "significantly": 1.4, "record": 1.3, "steep": 1.5, "massive": 1.5}

_TOKEN = re.compile(r"[a-z]+")


class LexiconScorer(SentimentScorer):
    name = "lexicon"

    def __init__(self, neutral_band: float = 0.15):
        self.neutral_band = neutral_band

    def _raw(self, text: str) -> tuple[float, int]:
        tokens = _TOKEN.findall(text.lower())
        total, hits = 0.0, 0
        for i, tok in enumerate(tokens):
            w = POSITIVE.get(tok, 0.0) - NEGATIVE.get(tok, 0.0)
            if w == 0.0:
                continue
            window = tokens[max(0, i - 3) : i]
            if any(t in NEGATORS for t in window):
                w = -w
            # Headlines put intensifiers on either side: "sharply lower", "drops sharply".
            for j in (i - 1, i + 1):
                if 0 <= j < len(tokens) and tokens[j] in INTENSIFIERS:
                    w *= INTENSIFIERS[tokens[j]]
                    break
            total += w
            hits += 1
        return total, hits

    def score_batch(self, texts: list[str]) -> list[SentimentResult]:
        out = []
        for text in texts:
            total, hits = self._raw(text)
            score = math.tanh(total / 2.0)  # squash to -1..+1
            confidence = min(1.0, 0.4 + 0.2 * hits) if hits else 0.3
            if score > self.neutral_band:
                label = "positive"
            elif score < -self.neutral_band:
                label = "negative"
            else:
                label = "neutral"
            out.append(SentimentResult(label=label, score=round(score, 4), confidence=round(confidence, 3)))
        return out
