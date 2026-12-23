"""End-to-end run: fetch -> dedup -> tag -> score -> store -> aggregate."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import timedelta

from .aggregate import aggregate
from .dedup import deduplicate
from .models import Article
from .sentiment import SentimentScorer
from .sources import NewsSource
from .store import Store
from .tagger import TickerTagger

log = logging.getLogger(__name__)

DEDUP_WINDOW_DAYS = 2  # a story re-syndicated within 2 days counts as the same story


@dataclass
class RunStats:
    fetched: int = 0
    after_dedup: int = 0
    tagged: int = 0
    new_saved: int = 0
    signals: int = 0


def run(sources: list[NewsSource], scorer: SentimentScorer, tagger: TickerTagger, store: Store) -> RunStats:
    stats = RunStats()
    raw: list[Article] = []
    for src in sources:
        try:
            got = src.fetch()
            log.info("%s: %d headlines", src.name, len(got))
            raw.extend(got)
        except Exception as exc:  # one bad feed must not kill the run
            log.error("source %s failed: %s", src.name, exc)
    stats.fetched = len(raw)

    known = store.known_uids()
    fresh = [a for a in raw if a.uid not in known]
    existing: list[str] = []
    if fresh:
        window_start = min(a.published_at for a in fresh) - timedelta(days=DEDUP_WINDOW_DAYS)
        existing = store.titles_since(window_start)
    unique = deduplicate(fresh, existing_titles=existing)
    stats.after_dedup = len(unique)

    tagged = [a for a in tagger.tag(unique) if a.tickers]
    stats.tagged = len(tagged)

    if tagged:
        for art, res in zip(tagged, scorer.score_batch([a.text for a in tagged])):
            art.sentiment, art.sentiment_label, art.confidence = res.score, res.label, res.confidence
        stats.new_saved = store.save_articles(tagged, scorer.name)

    signals = aggregate(store.load_articles())
    store.save_signals(signals)
    stats.signals = len(signals)
    return stats
