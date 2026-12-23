"""Source credibility weights.

Primary disclosures (exchange filings, regulator and central-bank releases)
outweigh wire services, which outweigh general news and blogs. Unknown
sources get a low default weight rather than being dropped.
"""
from __future__ import annotations

SOURCE_WEIGHTS: dict[str, float] = {
    # Primary disclosures
    "nse": 1.0,
    "bse": 1.0,
    "rbi": 1.0,
    "sebi": 1.0,
    # Wire services
    "reuters": 0.9,
    "pti": 0.85,
    "bloomberg": 0.9,
    # Business press
    "economic times": 0.75,
    "business standard": 0.75,
    "mint": 0.75,
    "moneycontrol": 0.7,
    "financial express": 0.7,
    "cnbc-tv18": 0.7,
}
DEFAULT_WEIGHT = 0.3


def source_weight(source: str) -> float:
    key = source.strip().lower()
    if key in SOURCE_WEIGHTS:
        return SOURCE_WEIGHTS[key]
    for name, w in SOURCE_WEIGHTS.items():
        if name in key:
            return w
    return DEFAULT_WEIGHT
