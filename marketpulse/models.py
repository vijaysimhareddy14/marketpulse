"""Core data types shared across the pipeline."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class Article:
    """One news item, as fetched from a source (headline + metadata only)."""

    title: str
    url: str
    source: str
    published_at: datetime  # timezone-aware
    summary: str = ""
    tickers: list[str] = field(default_factory=list)
    sentiment: float | None = None  # -1 (bearish) .. +1 (bullish)
    sentiment_label: str | None = None
    confidence: float | None = None

    @property
    def uid(self) -> str:
        """Stable id from the URL, so re-ingesting the same link is a no-op."""
        return hashlib.sha1(self.url.strip().lower().encode()).hexdigest()[:16]

    @property
    def text(self) -> str:
        return f"{self.title}. {self.summary}".strip(". ")


@dataclass
class DailySignal:
    """Aggregated sentiment for one ticker on one trading session."""

    ticker: str
    session: str  # YYYY-MM-DD trading date the news applies to
    score: float  # weighted mean sentiment, -1..+1
    n_articles: int
    n_positive: int
    n_negative: int
    top_sources: list[str]
