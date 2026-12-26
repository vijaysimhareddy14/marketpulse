"""Synthetic market for offline demos and tests.

Generates prices whose next-day return depends on today's news sentiment by
a controllable `effect`. With effect=0 there is nothing to learn, so a
correctly built (leak-free) pipeline must score AUC ~ 0.5 on it. That makes
it a useful guard against look-ahead bugs, not just a demo.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .models import DailySignal


def generate(tickers: list[str], days: int = 500, effect: float = 0.6, seed: int = 7,
             start: str = "2024-01-01", daily_vol: float = 0.015) -> tuple[pd.DataFrame, list[DailySignal]]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=days)
    frames, signals = [], []
    for ticker in tickers:
        has_news = rng.random(days) < 0.6
        sent = np.zeros(days)
        for t in range(days):  # persistent news mood (AR(1)), observed only on news days
            prev = sent[t - 1] if t else 0.0
            sent[t] = np.clip(0.5 * prev + rng.normal(0, 0.5), -1, 1)
        obs = np.where(has_news, sent, 0.0)
        ret = np.empty(days)
        ret[0] = 0.0
        # Return on day t+1 responds to sentiment observed on day t.
        ret[1:] = 0.0003 + effect * daily_vol * obs[:-1] + rng.normal(0, daily_vol, days - 1)
        close = 100 * np.cumprod(1 + ret)
        volume = rng.lognormal(13, 0.3, days) * (1 + 0.5 * np.abs(obs))
        frames.append(pd.DataFrame({"ticker": ticker, "date": dates, "open": close, "high": close,
                                    "low": close, "close": close, "volume": volume}))
        for t in np.flatnonzero(has_news):
            n = int(rng.integers(1, 6))
            signals.append(DailySignal(ticker=ticker, session=dates[t].date().isoformat(),
                                       score=round(float(obs[t]), 4), n_articles=n,
                                       n_positive=n if obs[t] > 0.15 else 0,
                                       n_negative=n if obs[t] < -0.15 else 0, top_sources=["synthetic"]))
    return pd.concat(frames, ignore_index=True), signals
