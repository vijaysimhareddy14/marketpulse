"""Daily OHLCV price data: load from CSV or (optionally) Yahoo Finance."""
from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

from .store import Store


def load_csv(path: str | Path) -> list[dict]:
    """CSV with a Date/date column and Open/High/Low/Close/Volume (any case).
    'Adj Close' is preferred over 'Close' when present, so splits and
    dividends don't show up as fake price jumps."""
    with Path(path).open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        cols = {c.lower().strip(): c for c in reader.fieldnames or []}
        close_col = cols.get("adj close") or cols.get("adj_close") or cols.get("close")
        if "date" not in cols or close_col is None:
            raise ValueError("CSV needs a Date column and a Close (or Adj Close) column")
        rows = []
        for r in reader:
            if not r[close_col] or r[close_col].lower() in ("null", "nan"):
                continue

            def num(name: str) -> float | None:
                col = cols.get(name)
                v = r.get(col) if col else None
                return float(v) if v not in (None, "", "null") else None

            rows.append({"date": pd.Timestamp(r[cols["date"]]).date().isoformat(),
                         "open": num("open"), "high": num("high"), "low": num("low"),
                         "close": float(r[close_col]), "volume": num("volume")})
    return rows


def fetch_yahoo(ticker: str, start: str, end: str | None = None) -> list[dict]:
    """NSE prices via yfinance (pip install -e '.[prices]'). INFY -> INFY.NS."""
    import yfinance as yf

    symbol = ticker if "." in ticker else f"{ticker}.NS"
    df = yf.download(symbol, start=start, end=end, auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"no price data for {symbol}")
    if isinstance(df.columns, pd.MultiIndex):  # newer yfinance returns (field, symbol)
        df.columns = df.columns.get_level_values(0)
    return [{"date": idx.date().isoformat(), "open": float(r["Open"]), "high": float(r["High"]),
             "low": float(r["Low"]), "close": float(r["Close"]), "volume": float(r["Volume"])}
            for idx, r in df.iterrows()]


def price_frame(store: Store, ticker: str | None = None) -> pd.DataFrame:
    rows = store.price_rows(ticker)
    df = pd.DataFrame(rows, columns=["ticker", "date", "open", "high", "low", "close", "volume"])
    df["date"] = pd.to_datetime(df["date"])
    return df
