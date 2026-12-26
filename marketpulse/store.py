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
CREATE TABLE IF NOT EXISTS prices (
    ticker TEXT NOT NULL,
    date TEXT NOT NULL,
    open REAL, high REAL, low REAL,
    close REAL NOT NULL,
    volume REAL,
    PRIMARY KEY (ticker, date)
);
-- Append-only prediction log: a forecast is written BEFORE its session closes
-- and is never updated except to attach the realised outcome.
CREATE TABLE IF NOT EXISTS predictions (
    ticker TEXT NOT NULL,
    for_session TEXT NOT NULL,
    model TEXT NOT NULL,
    made_at TEXT NOT NULL,
    prob_up REAL NOT NULL,
    drivers TEXT NOT NULL,
    outcome_return REAL,
    correct INTEGER,
    scored_at TEXT,
    PRIMARY KEY (ticker, for_session, model)
);
"""


class Store:
    def __init__(self, path: str | Path = "marketpulse.db"):
        # check_same_thread=False: the API opens a Store per request in a worker
        # thread; each connection is still used by one request only.
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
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

    # --- prices -----------------------------------------------------------------
    def save_prices(self, ticker: str, rows: list[dict]) -> int:
        """rows: dicts with date (YYYY-MM-DD), open, high, low, close, volume."""
        data = [(ticker.upper(), r["date"], r.get("open"), r.get("high"), r.get("low"),
                 float(r["close"]), r.get("volume")) for r in rows]
        with self.conn:
            self.conn.executemany("INSERT OR REPLACE INTO prices VALUES (?,?,?,?,?,?,?)", data)
        return len(data)

    def price_rows(self, ticker: str | None = None) -> list[tuple]:
        q, args = "SELECT ticker,date,open,high,low,close,volume FROM prices", ()
        if ticker:
            q, args = q + " WHERE ticker = ?", (ticker.upper(),)
        return list(self.conn.execute(q + " ORDER BY ticker, date", args))

    def price_tickers(self) -> list[str]:
        return [r[0] for r in self.conn.execute("SELECT DISTINCT ticker FROM prices ORDER BY ticker")]

    # --- prediction log ---------------------------------------------------------
    def log_prediction(self, ticker: str, for_session: str, model: str, made_at: str,
                       prob_up: float, drivers: list[dict]) -> bool:
        """Insert once; an existing forecast for the same session is never overwritten."""
        with self.conn:
            cur = self.conn.execute(
                "INSERT OR IGNORE INTO predictions (ticker,for_session,model,made_at,prob_up,drivers) "
                "VALUES (?,?,?,?,?,?)",
                (ticker.upper(), for_session, model, made_at, prob_up, json.dumps(drivers)))
        return cur.rowcount == 1

    def unscored_predictions(self) -> list[tuple]:
        return list(self.conn.execute(
            "SELECT ticker,for_session,model,prob_up FROM predictions WHERE correct IS NULL"))

    def score_prediction(self, ticker: str, for_session: str, model: str, ret: float,
                         correct: bool, scored_at: str) -> None:
        with self.conn:
            self.conn.execute(
                "UPDATE predictions SET outcome_return=?, correct=?, scored_at=? "
                "WHERE ticker=? AND for_session=? AND model=? AND correct IS NULL",
                (ret, int(correct), scored_at, ticker, for_session, model))

    def predictions(self, ticker: str | None = None) -> list[dict]:
        q, args = "SELECT * FROM predictions", ()
        if ticker:
            q, args = q + " WHERE ticker = ?", (ticker.upper(),)
        cols = ["ticker", "for_session", "model", "made_at", "prob_up", "drivers",
                "outcome_return", "correct", "scored_at"]
        out = []
        for r in self.conn.execute(q + " ORDER BY for_session, ticker", args):
            d = dict(zip(cols, r))
            d["drivers"] = json.loads(d["drivers"])
            d["correct"] = None if d["correct"] is None else bool(d["correct"])
            out.append(d)
        return out
