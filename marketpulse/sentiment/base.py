from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class SentimentResult:
    label: str  # "positive" | "negative" | "neutral"
    score: float  # signed, -1..+1
    confidence: float  # 0..1


class SentimentScorer(ABC):
    name: str = "base"

    @abstractmethod
    def score_batch(self, texts: list[str]) -> list[SentimentResult]:
        ...

    def score(self, text: str) -> SentimentResult:
        return self.score_batch([text])[0]
