"""Generic RSS 2.0 / Atom headline reader (stdlib XML, no feedparser dependency)."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import requests

from ..models import Article
from .base import NewsSource

_ATOM = "{http://www.w3.org/2005/Atom}"


def _parse_date(raw: str | None) -> datetime:
    if not raw:
        return datetime.now(timezone.utc)
    raw = raw.strip()
    try:
        dt = parsedate_to_datetime(raw)  # RFC 822 (RSS)
    except (TypeError, ValueError):
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))  # ISO 8601 (Atom)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def parse_feed(xml_text: str, source_name: str) -> list[Article]:
    root = ET.fromstring(xml_text)
    articles: list[Article] = []
    for item in root.iter("item"):  # RSS 2.0
        title, link = item.findtext("title"), item.findtext("link")
        if title and link:
            articles.append(Article(title=title.strip(), url=link.strip(), source=source_name,
                                    published_at=_parse_date(item.findtext("pubDate"))))
    for entry in root.iter(f"{_ATOM}entry"):  # Atom
        title = entry.findtext(f"{_ATOM}title")
        link_el = entry.find(f"{_ATOM}link")
        link = link_el.get("href") if link_el is not None else None
        if title and link:
            date = entry.findtext(f"{_ATOM}published") or entry.findtext(f"{_ATOM}updated")
            articles.append(Article(title=title.strip(), url=link.strip(), source=source_name,
                                    published_at=_parse_date(date)))
    return articles


class RssSource(NewsSource):
    name = "rss"

    def __init__(self, url: str, source_name: str, timeout: float = 10.0):
        self.url, self.source_name, self.timeout = url, source_name, timeout

    def fetch(self, since: datetime | None = None) -> list[Article]:
        resp = requests.get(self.url, timeout=self.timeout, headers={"User-Agent": "MarketPulse/0.1"})
        resp.raise_for_status()
        arts = parse_feed(resp.text, self.source_name)
        return [a for a in arts if since is None or a.published_at >= since]
