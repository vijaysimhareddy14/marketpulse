from datetime import date, datetime
from pathlib import Path

import pytest

from marketpulse import pipeline
from marketpulse.aggregate import is_trading_day, session_for
from marketpulse.evaluate import compute_metrics, evaluate, load_labelled
from marketpulse.sentiment import LexiconScorer
from marketpulse.sources import JsonFileSource
from marketpulse.store import Store
from marketpulse.tagger import TickerTagger

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample_news.json"


# --- NSE holiday calendar -------------------------------------------------------
@pytest.mark.parametrize("ts, expected", [
    ("2026-12-24T18:00:00+05:30", "2026-12-28"),  # Thu after close -> Fri is Christmas -> Mon
    ("2026-12-25T11:00:00+05:30", "2026-12-28"),  # news during a holiday -> next open day
    ("2026-11-09T16:00:00+05:30", "2026-11-11"),  # after close -> Nov 10 Diwali-Balipratipada -> Wed
    ("2026-01-23T17:00:00+05:30", "2026-01-27"),  # Fri evening -> Mon 26 Jan Republic Day -> Tue
])
def test_sessions_skip_nse_holidays(ts, expected):
    assert session_for(datetime.fromisoformat(ts)).isoformat() == expected


def test_trading_day_flags():
    assert not is_trading_day(date(2026, 10, 2))   # Gandhi Jayanti
    assert is_trading_day(date(2026, 10, 5))
    assert not is_trading_day(date(2026, 10, 3))   # Saturday


# --- evaluation -----------------------------------------------------------------
def test_metrics_hand_computed():
    y_true = ["positive", "positive", "negative", "neutral"]
    y_pred = ["positive", "neutral", "negative", "neutral"]
    r = compute_metrics(y_true, y_pred)
    assert r.accuracy == pytest.approx(0.75)
    # pos: P=1 R=.5 F1=.667 ; neg: 1/1/1 ; neu: P=.5 R=1 F1=.667
    assert r.macro_f1 == pytest.approx((2 / 3 + 1 + 2 / 3) / 3)
    assert r.confusion["positive"]["neutral"] == 1


def test_load_phrasebank_and_csv(tmp_path):
    pb = tmp_path / "Sentences_AllAgree.txt"
    pb.write_bytes("Operating profit rose to EUR 13.1 mn .@positive\nSales fell sharply .@negative\n".encode("latin-1"))
    csvf = tmp_path / "d.csv"
    csvf.write_text("text,label\nProfit surges,Positive\nMeeting on Monday,neutral\n", encoding="utf-8")
    assert load_labelled(pb) == [("Operating profit rose to EUR 13.1 mn .", "positive"),
                                 ("Sales fell sharply .", "negative")]
    rows = load_labelled(csvf)
    assert rows[0][1] == "positive"
    report = evaluate(LexiconScorer(), rows)
    assert report.n == 2 and "macro_f1" in report.format()


def test_bad_labels_rejected(tmp_path):
    f = tmp_path / "d.csv"
    f.write_text("text,label\nx,bullish\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_labelled(f)


# --- API ------------------------------------------------------------------------
@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from marketpulse.api import app

    db = tmp_path / "api.db"
    pipeline.run([JsonFileSource(SAMPLE)], LexiconScorer(), TickerTagger.from_file(), Store(db))
    monkeypatch.setenv("MARKETPULSE_DB", str(db))
    return TestClient(app)


def test_api_pulse_explains_score(client):
    r = client.get("/pulse/wipro")
    assert r.status_code == 200
    body = r.json()
    assert body["ticker"] == "WIPRO" and body["mood"] == "bearish"
    assert len(body["why"]) == 2 and all(w["url"].startswith("https://") for w in body["why"])
    assert abs(body["why"][0]["sentiment"]) >= abs(body["why"][1]["sentiment"])
    assert "Not investment advice" in body["disclaimer"]


def test_api_lists_and_404(client):
    assert "INFY" in client.get("/tickers").json()
    assert len(client.get("/signals", params={"ticker": "INFY"}).json()) == 2
    assert client.get("/pulse/NOPE").status_code == 404
    assert client.get("/pulse/INFY", params={"limit": 0}).status_code == 422
    assert client.get("/health").json()["status"] == "ok"
