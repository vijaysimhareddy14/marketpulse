"""Near-duplicate removal.

The same story is often syndicated by several outlets with small wording
changes ("Infosys Q3 profit rises 12%" vs "Infosys Q3 net profit up 12 pc").
Counting each copy would inflate sentiment, so we cluster headlines by
word-shingle Jaccard similarity and keep the copy from the most credible source.
"""
from __future__ import annotations

import re

from .credibility import source_weight
from .models import Article

_STOP = {"the", "a", "an", "of", "to", "in", "on", "for", "and", "as", "at", "by", "is", "its"}
_SYNONYMS = {"pc": "percent", "%": "percent", "per": "percent", "net": "", "up": "rises",
             "rise": "rises", "jumps": "rises", "climbs": "rises", "falls": "drops",
             "dips": "drops", "slips": "drops", "declines": "drops"}


def normalize(title: str) -> list[str]:
    title = title.lower().replace("%", " % ")
    tokens = re.findall(r"[a-z0-9%]+", title)
    out = []
    for t in tokens:
        t = _SYNONYMS.get(t, t)
        if t and t not in _STOP:
            out.append(t)
    return out


def shingles(tokens: list[str], k: int = 2) -> set[tuple[str, ...]]:
    if len(tokens) < k:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def deduplicate(
    articles: list[Article], threshold: float = 0.5, existing_titles: list[str] | None = None
) -> list[Article]:
    """Return one article per near-duplicate cluster.

    `existing_titles` are headlines already stored from earlier runs; a new
    article that duplicates one of them is dropped, so re-running the pipeline
    never re-adds a syndicated copy of a story it already has.

    Greedy single pass: O(n^2) over a day's headlines, which is a few hundred
    items at most, so this stays fast without an index.
    """
    prior = [shingles(normalize(t)) for t in (existing_titles or [])]
    # Most credible first, so it becomes the representative of its cluster.
    ranked = sorted(articles, key=lambda a: (-source_weight(a.source), a.published_at))
    kept: list[tuple[Article, set]] = []
    seen_uids: set[str] = set()
    for art in ranked:
        if art.uid in seen_uids:
            continue
        sh = shingles(normalize(art.title))
        if any(jaccard(sh, other) >= threshold for other in prior):
            continue
        if any(jaccard(sh, other) >= threshold for _, other in kept):
            continue
        kept.append((art, sh))
        seen_uids.add(art.uid)
    return sorted((a for a, _ in kept), key=lambda a: a.published_at)
