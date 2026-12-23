"""Finnhub company-news API (free tier). Needs FINNHUB_API_KEY in the environment."""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

import requests

from ..models import Article
from .base import NewsSource

BASE_URL = "https://finnhub.io/api/v1/company-news"


class FinnhubSource(NewsSource):
    name = "finnhub"

    def __init__(self, symbols: list[str], api_key: str | None = None, timeout: float = 10.0):
        self.symbols = symbols
        self.api_key = api_key or os.environ.get("FINNHUB_API_KEY")
        if not self.api_key:
            raise RuntimeError("Set FINNHUB_API_KEY (free key from finnhub.io)")
        self.timeout = timeout

    def fetch(self, since: datetime | None = None) -> list[Article]:
        since = since or datetime.now(timezone.utc) - timedelta(days=3)
        today = datetime.now(timezone.utc).date()
        out: list[Article] = []
        for sym in self.symbols:
            params = {"symbol": sym, "from": since.date().isoformat(), "to": today.isoformat()}
            # Key goes in a header, not the URL, so it never lands in logs.
            resp = requests.get(BASE_URL, params=params, timeout=self.timeout,
                                headers={"X-Finnhub-Token": self.api_key})
            resp.raise_for_status()
            for item in resp.json():
                if not item.get("headline") or not item.get("url"):
                    continue
                out.append(Article(
                    title=item["headline"],
                    url=item["url"],
                    source=item.get("source", "finnhub"),
                    published_at=datetime.fromtimestamp(item["datetime"], tz=timezone.utc),
                    summary=item.get("summary", "")[:300],
                ))
        return out
