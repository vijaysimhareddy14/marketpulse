"""SQLite persistence for scored articles and daily signals."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

from .models import Article, DailySignal

SCHEMA = """
CREATE TABLE IF NOT EXISTS articles (
    uid TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    url TEXT NOT NULL,
    source TEXT NOT NULL,
    published_at TEXT NOT NULL,
    tickers TEXT NOT NULL,
    sentiment REAL,
    sentiment_label TEXT,
    confidence REAL,
    scorer TEXT
);
CREATE INDEX IF NOT EXISTS idx_articles_published ON articles(published_at);
CREATE TABLE IF NOT EXISTS daily_signals (
    ticker TEXT NOT NULL,
    session TEXT NOT NULL,
    score REAL NOT NULL,
    n_articles INTEGER NOT NULL,
    n_positive INTEGER NOT NULL,
    n_negative INTEGER NOT NULL,
    top_sources TEXT NOT NULL,
    PRIMARY KEY (ticker, session)
);
"""


class Store:
    def __init__(self, path: str | Path = "marketpulse.db"):
        # check_same_thread=False: the API opens a Store per request in a worker
        # thread; each connection is still used by one request only.
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        self.conn.close()

    def known_uids(self) -> set[str]:
        return {r[0] for r in self.conn.execute("SELECT uid FROM articles")}

    def titles_since(self, since: datetime) -> list[str]:
        # published_at is stored as ISO text with offset; compare in Python to stay offset-safe.
        return [t for t, p in self.conn.execute("SELECT title, published_at FROM articles")
                if datetime.fromisoformat(p) >= since]

    def save_articles(self, articles: list[Article], scorer: str) -> int:
        rows = [
            (a.uid, a.title, a.url, a.source, a.published_at.isoformat(), json.dumps(a.tickers),
             a.sentiment, a.sentiment_label, a.confidence, scorer)
            for a in articles
        ]
        with self.conn:
            cur = self.conn.executemany(
                "INSERT OR IGNORE INTO articles VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
        return cur.rowcount

    def load_articles(self) -> list[Article]:
        out = []
        for r in self.conn.execute(
            "SELECT title,url,source,published_at,tickers,sentiment,sentiment_label,confidence FROM articles"
        ):
            out.append(Article(title=r[0], url=r[1], source=r[2], published_at=datetime.fromisoformat(r[3]),
                               tickers=json.loads(r[4]), sentiment=r[5], sentiment_label=r[6], confidence=r[7]))
        return out

    def save_signals(self, signals: list[DailySignal]) -> None:
        with self.conn:
            self.conn.executemany(
                "INSERT OR REPLACE INTO daily_signals VALUES (?,?,?,?,?,?,?)",
                [(s.ticker, s.session, s.score, s.n_articles, s.n_positive, s.n_negative,
                  json.dumps(s.top_sources)) for s in signals],
            )

    def signals(self, ticker: str | None = None) -> list[DailySignal]:
        q = "SELECT * FROM daily_signals"
        args: tuple = ()
        if ticker:
            q += " WHERE ticker = ?"
            args = (ticker.upper(),)
        q += " ORDER BY session, ticker"
        return [DailySignal(r[0], r[1], r[2], r[3], r[4], r[5], json.loads(r[6]))
                for r in self.conn.execute(q, args)]
