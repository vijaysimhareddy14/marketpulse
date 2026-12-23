"""Load headlines from a local JSON file (offline demo, tests, backfills)."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from ..models import Article
from .base import NewsSource


class JsonFileSource(NewsSource):
    name = "file"

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def fetch(self, since: datetime | None = None) -> list[Article]:
        rows = json.loads(self.path.read_text(encoding="utf-8"))
        out = []
        for r in rows:
            published = datetime.fromisoformat(r["published_at"])
            if since and published < since:
                continue
            out.append(
                Article(
                    title=r["title"],
                    url=r["url"],
                    source=r["source"],
                    published_at=published,
                    summary=r.get("summary", ""),
                )
            )
        return out
