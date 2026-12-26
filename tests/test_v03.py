"""Module 2: features, walk-forward model, backtest, forecast log."""
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from marketpulse.backtest import run_backtest
from marketpulse.features import ALL_FEATURES, PRICE_FEATURES, build_features, labelled
from marketpulse.forecast import predict_latest, score_predictions, track_record
from marketpulse.model import walk_forward
from marketpulse.prices import load_csv
from marketpulse.store import Store
from marketpulse.synthetic import generate

TICKERS = ["AAA", "BBB", "CCC", "DDD"]


@pytest.fixture(scope="module")
def market():
    return generate(TICKERS, days=400, effect=0.6, seed=3)


# --- no look-ahead ----------------------------------------------------------------
def test_features_do_not_change_when_future_changes(market):
    prices, signals = market
    base = build_features(prices, signals)
    cut = pd.Timestamp(prices["date"].iloc[250])
    shocked = prices.copy()
    shocked.loc[shocked["date"] > cut, ["close", "volume"]] *= 3.0  # rewrite the future
    after = build_features(shocked, signals)
    past = base["date"] <= cut
    pd.testing.assert_frame_equal(base.loc[past, ALL_FEATURES], after.loc[past, ALL_FEATURES])


def test_target_is_next_day_direction(market):
    df = build_features(*market)
    g = df[df["ticker"] == "AAA"].sort_values("date")
    expected = (g["close"].shift(-1) > g["close"]).astype(float).iloc[:-1]
    assert (g["target"].iloc[:-1].values == expected.values).all()
    assert np.isnan(g["target"].iloc[-1])  # tomorrow is unknown


def test_no_fake_edge_when_there_is_no_signal():
    prices, signals = generate(TICKERS, days=400, effect=0.0, seed=11)
    rep = run_backtest(walk_forward(build_features(prices, signals), ALL_FEATURES), "null")
    assert 0.44 < rep.auc < 0.56  # a leak would show up as AUC well above 0.5


def test_sentiment_adds_signal_when_it_exists(market):
    df = build_features(*market)
    price_only = run_backtest(walk_forward(df, PRICE_FEATURES), "p")
    with_sent = run_backtest(walk_forward(df, ALL_FEATURES), "p+s")
    assert with_sent.auc > price_only.auc + 0.03
    assert with_sent.auc > 0.54


def test_walk_forward_is_strictly_out_of_sample(market):
    df = build_features(*market)
    preds = walk_forward(df, ALL_FEATURES, min_train_days=120, step_days=21)
    first_test = preds["date"].min()
    all_dates = np.sort(labelled(df, ALL_FEATURES)["date"].unique())
    assert first_test == all_dates[120]  # first 120 days are training only
    assert not preds.duplicated(["ticker", "date"]).any()


# --- backtest accounting ------------------------------------------------------------
def test_backtest_costs_and_buy_hold():
    dates = pd.bdate_range("2026-01-01", periods=4)
    preds = pd.DataFrame({"ticker": "X", "date": dates, "next_return": [0.01, 0.01, -0.01, 0.01],
                          "target": [1, 1, 0, 1], "prob_up": [0.9, 0.9, 0.1, 0.9]})
    r = run_backtest(preds, threshold=0.5, cost_bps=10)
    # in, hold, out, in  -> 3 trades at 10 bps; returns +1% +1% 0 +1%
    gross = 1.01 * 1.01 * 1.0 * 1.01
    net = (1.01 - 0.001) * 1.01 * (1 - 0.001) * (1.01 - 0.001)
    assert r.trades == 3
    assert r.strategy_return == pytest.approx(net - 1, abs=1e-9)
    assert r.strategy_return < gross - 1
    assert r.buy_hold_return == pytest.approx(1.01 ** 3 * 0.99 - 1)
    assert r.accuracy == 1.0


# --- forecast log -------------------------------------------------------------------
def _store_with(market, tmp_path):
    prices, signals = market
    store = Store(tmp_path / "f.db")
    for t, g in prices.groupby("ticker"):
        store.save_prices(t, [{**r, "date": r["date"].date().isoformat()} for r in g.to_dict("records")])
    store.save_signals(signals)
    return store, prices


def test_forecast_log_is_honest_and_append_only(market, tmp_path):
    store, prices = _store_with(market, tmp_path)
    last = prices["date"].max()
    before_open = datetime(last.year, last.month, last.day, 12, 0, tzinfo=timezone.utc)  # 17:30 IST

    logged = predict_latest(store, now=before_open)
    assert {p["ticker"] for p in logged} == set(TICKERS)
    assert all(0 < p["prob_up"] < 1 and len(p["drivers"]) == 3 for p in logged)
    session = logged[0]["for_session"]
    assert pd.Timestamp(session) > last

    # Re-running cannot overwrite an existing forecast.
    assert predict_latest(store, now=before_open) == []

    # A forecast for a session that has already closed is refused.
    store2, _ = _store_with(market, tmp_path / "late")
    too_late = datetime(2099, 1, 1, tzinfo=timezone.utc)
    assert predict_latest(store2, now=too_late) == []


def test_scoring_and_track_record(market, tmp_path):
    store, prices = _store_with(market, tmp_path)
    last = prices["date"].max()
    logged = predict_latest(store, now=datetime(last.year, last.month, last.day, 12, tzinfo=timezone.utc))
    session = logged[0]["for_session"]
    assert track_record(store)["pending"] == len(TICKERS)

    # The session happens: AAA up 2%, others down 1%.
    for t in TICKERS:
        prev = prices[prices["ticker"] == t]["close"].iloc[-1]
        store.save_prices(t, [{"date": session, "close": prev * (1.02 if t == "AAA" else 0.99), "volume": 1}])
    assert score_predictions(store) == len(TICKERS)
    assert score_predictions(store) == 0  # idempotent

    tr = track_record(store)
    assert tr["scored"] == len(TICKERS) and tr["pending"] == 0
    aaa = next(p for p in tr["predictions"] if p["ticker"] == "AAA")
    assert aaa["outcome_return"] == pytest.approx(0.02)
    assert aaa["correct"] == (aaa["prob_up"] > 0.5)
    assert tr["always_up_accuracy"] == pytest.approx(0.25)


def test_api_forecast_and_track_record(market, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from marketpulse.api import app

    store, prices = _store_with(market, tmp_path)
    last = prices["date"].max()
    predict_latest(store, now=datetime(last.year, last.month, last.day, 12, tzinfo=timezone.utc))
    monkeypatch.setenv("MARKETPULSE_DB", str(tmp_path / "f.db"))
    c = TestClient(app)
    f = c.get("/forecast/aaa").json()
    assert f["ticker"] == "AAA" and f["direction"] in ("up", "down") and f["drivers"]
    assert c.get("/forecast/ZZZ").status_code == 404
    tr = c.get("/track-record").json()
    assert tr["total"] == len(TICKERS) and "Not investment advice" in tr["disclaimer"]


# --- price CSV ----------------------------------------------------------------------
def test_load_csv_prefers_adjusted_close(tmp_path):
    f = tmp_path / "p.csv"
    f.write_text("Date,Open,High,Low,Close,Adj Close,Volume\n"
                 "2026-01-02,10,11,9,10.5,10.0,1000\n2026-01-05,null,null,null,null,null,null\n",
                 encoding="utf-8")
    rows = load_csv(f)
    assert rows == [{"date": "2026-01-02", "open": 10.0, "high": 11.0, "low": 9.0, "close": 10.0, "volume": 1000.0}]
