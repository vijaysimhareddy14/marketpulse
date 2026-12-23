"""Map headlines to NSE tickers.

Matches whole-word company aliases (case-insensitive). Short or ambiguous
aliases (e.g. "ITC", "L&T") are matched case-sensitively to avoid false hits
on ordinary words.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .models import Article

DEFAULT_UNIVERSE = Path(__file__).resolve().parent.parent / "data" / "tickers.json"


class TickerTagger:
    def __init__(self, universe: dict[str, list[str]]):
        self._patterns: list[tuple[str, re.Pattern]] = []
        for ticker, aliases in universe.items():
            for alias in aliases:
                case_sensitive = alias.isupper() and len(alias) <= 4
                flags = 0 if case_sensitive else re.IGNORECASE
                pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", flags)
                self._patterns.append((ticker, pat))

    @classmethod
    def from_file(cls, path: str | Path = DEFAULT_UNIVERSE) -> "TickerTagger":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def tag_text(self, text: str) -> list[str]:
        found: list[str] = []
        for ticker, pat in self._patterns:
            if ticker not in found and pat.search(text):
                found.append(ticker)
        return found

    def tag(self, articles: list[Article]) -> list[Article]:
        for art in articles:
            art.tickers = self.tag_text(art.text)
        return articles
