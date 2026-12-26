"""Live forecasts and the public track record.

`predict_latest` writes one forecast per stock for the NEXT trading session,
timestamped now. It refuses to log a forecast for a session that has already
closed, so the log can't be back-filled with hindsight. `score_predictions`
later attaches the realised return. `track_record` summarises the results.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from .aggregate import IST, MARKET_CLOSE, next_trading_day
from .features import ALL_FEATURES, build_features
from .model import explain, fit_full
from .prices import price_frame
from .store import Store


def _session_close_utc(session: str) -> datetime:
    d = datetime.fromisoformat(session).date()
    return datetime.combine(d, MARKET_CLOSE, tzinfo=IST).astimezone(timezone.utc)


def predict_latest(store: Store, model: str = "logit", now: datetime | None = None,
                   features: list[str] = ALL_FEATURES) -> list[dict]:
    now = now or datetime.now(timezone.utc)
    df = build_features(price_frame(store), store.signals())
    if df.empty:
        return []
    pipe = fit_full(df, features, model)
    logged = []
    for ticker, g in df.groupby("ticker"):
        row = g.sort_values("date").iloc[-1]
        if row[features].isna().any():
            continue
        for_session = next_trading_day(row["date"].date() + timedelta(days=1)).isoformat()
        if now >= _session_close_utc(for_session):
            continue  # too late: that session's result is already known
        prob = float(pipe.predict_proba(row[features].to_frame().T.astype(float))[0, 1])
        drivers = explain(pipe, row, features)
        if store.log_prediction(ticker, for_session, model, now.isoformat(), round(prob, 4), drivers):
            logged.append({"ticker": ticker, "for_session": for_session, "prob_up": round(prob, 4),
                           "drivers": drivers})
    return logged


def score_predictions(store: Store, now: datetime | None = None) -> int:
    now = now or datetime.now(timezone.utc)
    prices = price_frame(store)
    scored = 0
    for ticker, session, model, prob in store.unscored_predictions():
        g = prices[prices["ticker"] == ticker].sort_values("date")
        day = pd.Timestamp(session)
        if day not in set(g["date"]):
            continue
        prev = g[g["date"] < day]
        if prev.empty:
            continue
        ret = float(g.loc[g["date"] == day, "close"].iloc[0] / prev["close"].iloc[-1] - 1)
        store.score_prediction(ticker, session, model, round(ret, 6), (prob > 0.5) == (ret > 0), now.isoformat())
        scored += 1
    return scored


def track_record(store: Store, ticker: str | None = None) -> dict:
    preds = store.predictions(ticker)
    done = [p for p in preds if p["correct"] is not None]
    summary = {"total": len(preds), "scored": len(done), "pending": len(preds) - len(done),
               "accuracy": None, "brier": None, "always_up_accuracy": None}
    if done:
        y = np.array([p["outcome_return"] > 0 for p in done], dtype=int)
        prob = np.array([p["prob_up"] for p in done])
        summary.update(accuracy=round(float(np.mean([p["correct"] for p in done])), 4),
                       brier=round(float(brier_score_loss(y, prob, labels=[0, 1])), 4),
                       always_up_accuracy=round(float(y.mean()), 4))
    summary["predictions"] = preds
    return summary
