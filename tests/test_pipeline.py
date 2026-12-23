from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from marketpulse import pipeline
from marketpulse.aggregate import aggregate, session_for
from marketpulse.credibility import DEFAULT_WEIGHT, source_weight
from marketpulse.dedup import deduplicate
from marketpulse.models import Article
from marketpulse.sentiment import LexiconScorer
from marketpulse.sources import JsonFileSource
from marketpulse.sources.rss import parse_feed
from marketpulse.store import Store
from marketpulse.tagger import TickerTagger

IST = ZoneInfo("Asia/Kolkata")
SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample_news.json"


def art(title, source="Reuters", when="2026-12-14T10:00:00+05:30", url=None):
    return Article(title=title, url=url or f"https://x.invalid/{abs(hash(title))}", source=source,
                   published_at=datetime.fromisoformat(when))


# --- session assignment (look-ahead bias guard) ---------------------------------
@pytest.mark.parametrize("ts, expected", [
    ("2026-12-14T10:00:00+05:30", "2026-12-14"),  # Mon, market hours -> same day
    ("2026-12-14T15:29:59+05:30", "2026-12-14"),  # just before close
    ("2026-12-14T15:30:00+05:30", "2026-12-15"),  # at close -> next session
    ("2026-12-18T18:00:00+05:30", "2026-12-21"),  # Fri evening -> Monday
    ("2026-12-19T11:00:00+05:30", "2026-12-21"),  # Saturday -> Monday
    ("2026-12-14T05:00:00+00:00", "2026-12-14"),  # UTC input converted to IST (10:30)
])
def test_session_for(ts, expected):
    assert session_for(datetime.fromisoformat(ts)).isoformat() == expected


# --- dedup ----------------------------------------------------------------------
def test_dedup_merges_syndicated_copies_and_keeps_most_credible():
    a = art("Infosys Q3 profit rises 12% on strong deal wins", source="Moneycontrol")
    b = art("Infosys Q3 net profit up 12 pc on strong deal wins", source="Reuters")
    c = art("Wipro misses revenue estimates", source="Mint")
    out = deduplicate([a, b, c])
    assert len(out) == 2
    assert {x.source for x in out} == {"Reuters", "Mint"}


def test_dedup_against_previously_stored_titles():
    new = art("Infosys Q3 net profit up 12 pc on strong deal wins", source="PTI")
    out = deduplicate([new], existing_titles=["Infosys Q3 profit rises 12% on strong deal wins"])
    assert out == []


def test_dedup_same_url_counted_once():
    a = art("Headline one", url="https://x.invalid/same")
    b = art("Completely different words", url="https://X.invalid/SAME ")
    assert len(deduplicate([a, b])) == 1


# --- tagging --------------------------------------------------------------------
def test_tagger_aliases_and_case_sensitivity():
    t = TickerTagger.from_file()
    assert t.tag_text("RIL board approves dividend") == ["RELIANCE"]
    assert t.tag_text("Tata Motors JLR sales") == ["TATAMOTORS"]
    assert set(t.tag_text("SBI and HDFC Bank results")) == {"SBIN", "HDFCBANK"}
    # short upper-case aliases must not match ordinary lower-case words
    assert t.tag_text("the itc of it all, sbi") == []


# --- sentiment ------------------------------------------------------------------
def test_lexicon_direction_and_negation():
    s = LexiconScorer()
    assert s.score("Profit surges, beats estimates").label == "positive"
    assert s.score("Shares plunge after fraud probe").label == "negative"
    assert s.score("Company not facing any probe").score > 0  # negated negative
    assert s.score("Board meeting scheduled for Monday").label == "neutral"
    assert s.score("Sales drop sharply").score < s.score("Sales drop").score


def test_credibility_weights():
    assert source_weight("NSE") > source_weight("Reuters") > source_weight("Moneycontrol")
    assert source_weight("some-blog.example") == DEFAULT_WEIGHT
    assert source_weight("Reuters India") == source_weight("Reuters")


# --- aggregation ----------------------------------------------------------------
def test_aggregate_weights_credible_sources_more():
    pos = art("good", source="NSE")
    neg = art("bad", source="unknown-blog")
    for a, sc in ((pos, 0.8), (neg, -0.8)):
        a.tickers, a.sentiment, a.confidence = ["INFY"], sc, 0.9
        a.sentiment_label = "positive" if sc > 0 else "negative"
    [sig] = aggregate([pos, neg])
    assert sig.score > 0
    assert (sig.n_positive, sig.n_negative, sig.n_articles) == (1, 1, 2)


# --- RSS parsing ----------------------------------------------------------------
def test_parse_rss_and_atom():
    rss = """<rss><channel><item><title>Infosys rises</title><link>https://a.invalid/1</link>
             <pubDate>Mon, 14 Dec 2026 04:30:00 GMT</pubDate></item></channel></rss>"""
    atom = """<feed xmlns="http://www.w3.org/2005/Atom"><entry><title>Wipro drops</title>
              <link href="https://a.invalid/2"/><updated>2026-12-14T04:30:00Z</updated></entry></feed>"""
    [r] = parse_feed(rss, "Reuters")
    [a] = parse_feed(atom, "Mint")
    assert r.title == "Infosys rises" and r.published_at.tzinfo is not None
    assert a.url == "https://a.invalid/2" and a.source == "Mint"


# --- end to end -----------------------------------------------------------------
def test_pipeline_end_to_end_and_idempotent(tmp_path):
    store = Store(tmp_path / "t.db")
    src, tagger, scorer = JsonFileSource(SAMPLE), TickerTagger.from_file(), LexiconScorer()

    first = pipeline.run([src], scorer, tagger, store)
    assert first.fetched == 14
    assert first.after_dedup == 13          # one syndicated Infosys copy removed
    assert first.tagged == 11               # RBI policy + monsoon stories have no ticker
    assert first.new_saved == 11

    infy = store.signals("INFY")
    assert [s.session for s in infy] == ["2026-12-14", "2026-12-15"]  # 16:10 filing -> next day
    assert all(s.score > 0 for s in infy)
    assert all(s.score < 0 for s in store.signals("WIPRO"))
    assert [s.session for s in store.signals("RELIANCE")] == ["2026-12-21"]  # Sat/after-close -> Mon

    second = pipeline.run([src], scorer, tagger, store)   # re-run: nothing new
    assert second.new_saved == 0 and second.signals == first.signals
