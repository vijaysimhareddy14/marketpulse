"""Feature engineering for next-session direction.

Row (ticker, t) holds only information available at the close of session t:
  * price features from closes/volumes up to and including t
  * the news-sentiment signal for session t, i.e. news published before
    t's 15:30 close (see aggregate.session_for)
Target: 1 if close[t+1] > close[t], else 0. The last row per ticker has no
target yet; it is the row used for a live forecast.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .models import DailySignal

PRICE_FEATURES = ["ret_1", "ret_5", "ret_10", "vol_10", "rsi_14", "dist_ma20", "volume_z20"]
SENTIMENT_FEATURES = ["sent", "sent_ma3", "sent_change", "news_count"]
ALL_FEATURES = PRICE_FEATURES + SENTIMENT_FEATURES

FEATURE_LABELS = {
    "ret_1": "1-day return", "ret_5": "5-day return", "ret_10": "10-day return",
    "vol_10": "10-day volatility", "rsi_14": "RSI (14)", "dist_ma20": "distance from 20-day average",
    "volume_z20": "unusual volume", "sent": "today's news sentiment", "sent_ma3": "3-day news sentiment",
    "sent_change": "change in news sentiment", "news_count": "amount of news",
}


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(100.0).where(loss.notna())


def _one_ticker(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("date").copy()
    c = g["close"]
    r1 = c.pct_change()
    g["ret_1"] = r1
    g["ret_5"] = c.pct_change(5)
    g["ret_10"] = c.pct_change(10)
    g["vol_10"] = r1.rolling(10).std()
    g["rsi_14"] = (_rsi(c) - 50) / 50  # centred to -1..1
    g["dist_ma20"] = c / c.rolling(20).mean() - 1
    vol = g["volume"].astype(float)
    g["volume_z20"] = (vol - vol.rolling(20).mean()) / vol.rolling(20).std().replace(0, np.nan)
    g["sent_ma3"] = g["sent"].rolling(3, min_periods=1).mean()
    g["sent_change"] = g["sent"].diff().fillna(0.0)
    g["next_return"] = c.shift(-1) / c - 1
    g["target"] = (g["next_return"] > 0).astype(float).where(g["next_return"].notna())
    return g


def build_features(prices: pd.DataFrame, signals: list[DailySignal]) -> pd.DataFrame:
    """prices: columns ticker, date, close, volume (+ optional OHLC)."""
    if prices.empty:
        return pd.DataFrame(columns=["ticker", "date", *ALL_FEATURES, "next_return", "target"])
    sig = pd.DataFrame([{"ticker": s.ticker, "date": pd.Timestamp(s.session), "sent": s.score,
                         "news_count": np.log1p(s.n_articles)} for s in signals],
                       columns=["ticker", "date", "sent", "news_count"])
    df = prices.merge(sig, on=["ticker", "date"], how="left")
    # No news that day is information too: neutral sentiment, zero articles.
    df["sent"] = df["sent"].fillna(0.0)
    df["news_count"] = df["news_count"].fillna(0.0)
    if df["volume"].isna().all():
        df["volume"] = 1.0
    out = pd.concat([_one_ticker(g) for _, g in df.groupby("ticker", sort=True)], ignore_index=True)
    out["volume_z20"] = out["volume_z20"].fillna(0.0)
    return out.sort_values(["date", "ticker"]).reset_index(drop=True)


def labelled(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Rows usable for training/evaluation: all features present and target known."""
    return df.dropna(subset=[*features, "target"])
