"""Read-only HTTP API over the MarketPulse database.

    pip install -e ".[api]"
    MARKETPULSE_DB=marketpulse.db uvicorn marketpulse.api:app --reload

Endpoints
    GET /health
    GET /tickers                    stocks with at least one signal
    GET /signals?ticker=INFY        daily signals (optionally one stock)
    GET /pulse/{ticker}             latest signal + the headlines behind it ("why")
    GET /forecast/{ticker}          latest next-session forecast + top drivers
    GET /track-record               all logged forecasts and their accuracy
"""
from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import asdict

from fastapi import Depends, FastAPI, HTTPException, Query

from . import __version__
from .aggregate import session_for
from .store import Store

DISCLAIMER = "Research signal derived from news sentiment. Not investment advice."

app = FastAPI(title="MarketPulse API", version=__version__)


def get_store() -> Iterator[Store]:
    store = Store(os.environ.get("MARKETPULSE_DB", "marketpulse.db"))
    try:
        yield store
    finally:
        store.close()


def _mood(score: float) -> str:
    if score >= 0.25:
        return "bullish"
    if score <= -0.25:
        return "bearish"
    return "neutral"


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.get("/tickers")
def tickers(store: Store = Depends(get_store)) -> list[str]:
    return sorted({s.ticker for s in store.signals()})


@app.get("/signals")
def signals(ticker: str | None = Query(None, min_length=1, max_length=20),
            store: Store = Depends(get_store)) -> list[dict]:
    return [asdict(s) for s in store.signals(ticker)]


@app.get("/pulse/{ticker}")
def pulse(ticker: str, limit: int = Query(5, ge=1, le=20), store: Store = Depends(get_store)) -> dict:
    ticker = ticker.upper()
    rows = store.signals(ticker)
    if not rows:
        raise HTTPException(404, f"no signals for {ticker}")
    latest = rows[-1]
    drivers = [a for a in store.load_articles()
               if ticker in a.tickers and session_for(a.published_at).isoformat() == latest.session]
    # Strongest-opinion headlines first: these are what moved the score.
    drivers.sort(key=lambda a: abs(a.sentiment or 0.0), reverse=True)
    return {
        "ticker": ticker,
        "session": latest.session,
        "score": latest.score,
        "mood": _mood(latest.score),
        "articles": latest.n_articles,
        "positive": latest.n_positive,
        "negative": latest.n_negative,
        "why": [{"title": a.title, "source": a.source, "url": a.url, "sentiment": a.sentiment,
                 "label": a.sentiment_label, "published_at": a.published_at.isoformat()}
                for a in drivers[:limit]],
        "history": [{"session": s.session, "score": s.score} for s in rows[-30:]],
        "disclaimer": DISCLAIMER,
    }


@app.get("/forecast/{ticker}")
def forecast(ticker: str, store: Store = Depends(get_store)) -> dict:
    """Most recent logged forecast for a stock, with the factors behind it."""
    rows = store.predictions(ticker)
    if not rows:
        raise HTTPException(404, f"no forecasts for {ticker.upper()}")
    latest = rows[-1]
    return {**latest, "direction": "up" if latest["prob_up"] > 0.5 else "down", "disclaimer": DISCLAIMER}


@app.get("/track-record")
def track_record_endpoint(ticker: str | None = Query(None, min_length=1, max_length=20),
                          store: Store = Depends(get_store)) -> dict:
    """Every forecast ever logged, timestamped before its session, and how it turned out."""
    from .forecast import track_record

    return {**track_record(store, ticker), "disclaimer": DISCLAIMER}
