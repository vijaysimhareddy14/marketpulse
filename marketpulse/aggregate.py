"""Roll article-level sentiment up to one signal per ticker per trading session.

Session assignment matters for avoiding look-ahead bias: news published after
the NSE close (15:30 IST) can only affect the *next* session's price, so it is
assigned to the next trading day. Weekends roll forward to Monday.
(Exchange holidays are not modelled yet; see README roadmap.)
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from .credibility import source_weight
from .models import Article, DailySignal

IST = ZoneInfo("Asia/Kolkata")
MARKET_CLOSE = time(15, 30)


def next_weekday(d: date) -> date:
    while d.weekday() >= 5:  # Sat=5, Sun=6
        d += timedelta(days=1)
    return d


def session_for(published_at: datetime) -> date:
    local = published_at.astimezone(IST)
    d = local.date()
    if local.time() >= MARKET_CLOSE or d.weekday() >= 5:
        d += timedelta(days=1)
    return next_weekday(d)


def aggregate(articles: list[Article], min_confidence: float = 0.0) -> list[DailySignal]:
    """Credibility- and confidence-weighted mean sentiment per (ticker, session)."""
    buckets: dict[tuple[str, date], list[Article]] = defaultdict(list)
    for art in articles:
        if art.sentiment is None or not art.tickers:
            continue
        if (art.confidence or 0.0) < min_confidence:
            continue
        for t in art.tickers:
            buckets[(t, session_for(art.published_at))].append(art)

    signals = []
    for (ticker, session), arts in sorted(buckets.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        weights = [source_weight(a.source) * (a.confidence or 0.5) for a in arts]
        total_w = sum(weights) or 1.0
        score = sum(w * a.sentiment for w, a in zip(weights, arts)) / total_w
        src_counts = Counter(a.source for a in arts)
        signals.append(
            DailySignal(
                ticker=ticker,
                session=session.isoformat(),
                score=round(score, 4),
                n_articles=len(arts),
                n_positive=sum(a.sentiment_label == "positive" for a in arts),
                n_negative=sum(a.sentiment_label == "negative" for a in arts),
                top_sources=[s for s, _ in src_counts.most_common(3)],
            )
        )
    return signals
