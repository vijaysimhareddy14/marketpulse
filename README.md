# MarketPulse 📈

**News sentiment pipeline for NSE-listed stocks.** MarketPulse reads headlines from credible sources, removes syndicated duplicates, maps each story to its stock, scores it with FinBERT, and rolls everything up into one daily sentiment signal per stock — without look-ahead bias.

> Module 1 of a larger project: news sentiment → price-prediction model → public website with a timestamped track record.
> This is a research tool, not investment advice.

```
$ marketpulse run --source sample
fetched=14  after_dedup=13  tagged=11  new_saved=11  signals=8

$ marketpulse signals
session     ticker       score  pulse                    n  +  -  sources
2026-12-14  INFY         +0.95  [          |█████████ ]  1  1  0  Reuters
2026-12-14  WIPRO        -0.55  [    ██████|          ]  2  0  2  Economic Times, Moneycontrol
2026-12-15  INFY         +0.38  [          |████      ]  1  1  0  NSE
2026-12-17  SBIN         -0.64  [    ██████|          ]  1  0  1  SEBI
2026-12-21  RELIANCE     +0.88  [          |█████████ ]  2  2  0  BSE, Financial Express
```
*(Output above uses the bundled synthetic sample data and the lexicon scorer.)*

## Pipeline

```
 Sources                 Clean                     Score                Signal
┌───────────────┐   ┌──────────────────┐   ┌──────────────────┐   ┌──────────────────────┐
│ RSS / Atom    │   │ URL-level dedup  │   │ FinBERT          │   │ Session assignment   │
│ Finnhub API   │──▶│ Near-dup cluster │──▶│ (ProsusAI)       │──▶│ (15:30 IST cutoff)   │
│ JSON backfill │   │ Ticker tagging   │   │ or lexicon       │   │ Credibility-weighted │
└───────────────┘   └──────────────────┘   └──────────────────┘   │ mean → SQLite        │
                                                                    └──────────────────────┘
```

| Stage | What it does | Why it matters |
|---|---|---|
| **Ingest** | RSS 2.0 / Atom (stdlib XML), Finnhub company news, JSON files | Pluggable `NewsSource` interface; stores headline + link only, never full article text |
| **Dedup** | Word-bigram Jaccard clustering with finance-aware normalisation ("up 12 pc" ≈ "rises 12%"); also checks against already-stored headlines | One story syndicated by 5 outlets must count once, not 5 times — and re-runs must not re-add copies |
| **Tag** | Whole-word alias matching to NSE symbols; short upper-case aliases (SBI, RIL, ITC) matched case-sensitively | Avoids false hits like "itc" inside ordinary text |
| **Score** | FinBERT → P(pos) − P(neg) ∈ [−1, 1]; dependency-free lexicon fallback with negation + intensifiers | Runs in CI/offline; FinBERT when available |
| **Weight** | Source credibility: exchange/regulator filings 1.0 › wires 0.85–0.9 › business press 0.7–0.75 › unknown 0.3 | An NSE filing should outweigh a blog post |
| **Aggregate** | News at/after 15:30 IST, on weekends or on NSE trading holidays rolls to the next open session (official 2026 NSE calendar) | **Prevents look-ahead bias** when this signal is later joined with prices |
| **Evaluate** | Accuracy, macro-F1, per-class P/R/F1 and confusion matrix on Financial PhraseBank or any labelled CSV | Lets you prove FinBERT beats the baseline with numbers |
| **Serve** | FastAPI: `/pulse/{ticker}` returns the latest score, mood, 30-session history and the headlines that drove it, with links | The "why" behind every score, ready for the website |
| **Store** | SQLite, idempotent inserts keyed on URL hash | Safe to run on a schedule |

## Quick start

```bash
git clone https://github.com/vijaysimhareddy14/marketpulse.git
cd marketpulse
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # lexicon scorer only (light)
pip install -e ".[dev,finbert]"    # + FinBERT (downloads ~440 MB model on first run)

pytest -q                          # 25 tests
marketpulse run --source sample    # offline demo
marketpulse signals --ticker INFY
```

Measure the sentiment model (download Financial PhraseBank's `Sentences_AllAgree.txt` first):

```bash
marketpulse evaluate Sentences_AllAgree.txt --scorer lexicon
marketpulse evaluate Sentences_AllAgree.txt --scorer finbert
```

Run the API:

```bash
pip install -e ".[api]"
MARKETPULSE_DB=marketpulse.db uvicorn marketpulse.api:app --reload
curl localhost:8000/pulse/WIPRO
```

```json
{
  "ticker": "WIPRO", "session": "2026-12-14", "score": -0.55, "mood": "bearish",
  "articles": 2, "positive": 0, "negative": 2,
  "why": [
    {"title": "[SAMPLE] Wipro misses revenue estimates as client spending slows", "source": "Economic Times", "...": "..."},
    {"title": "[SAMPLE] Wipro shares slip after weak guidance", "source": "Moneycontrol", "...": "..."}
  ],
  "history": [{"session": "2026-12-14", "score": -0.55}],
  "disclaimer": "Research signal derived from news sentiment. Not investment advice."
}
```

| Endpoint | Returns |
|---|---|
| `GET /health` | status + version |
| `GET /tickers` | stocks that have signals |
| `GET /signals?ticker=INFY` | daily signals |
| `GET /pulse/{ticker}?limit=5` | latest score, mood, history, top headlines behind it |

Live sources:

```bash
# Any RSS/Atom feed you are permitted to use
marketpulse run --source rss --feed-url "<feed url>" --feed-name "Economic Times"

# Finnhub (free key at finnhub.io; check which exchanges your plan covers)
export FINNHUB_API_KEY=...
marketpulse run --source finnhub --symbols RELIANCE.NS INFY.NS
```

## Project layout

```
marketpulse/
├── sources/        # NewsSource interface + RSS, Finnhub, JSON implementations
├── sentiment/      # SentimentScorer interface + FinBERT and lexicon scorers
├── dedup.py        # near-duplicate clustering
├── tagger.py       # headline → NSE ticker
├── credibility.py  # source weights
├── aggregate.py    # session assignment + weighted daily signal
├── store.py        # SQLite persistence
├── pipeline.py     # orchestration
├── evaluate.py     # accuracy / macro-F1 / confusion matrix
├── api.py          # FastAPI read API
└── cli.py
data/tickers.json   # NIFTY-heavyweight alias universe (15 stocks, easy to extend)
data/nse_holidays.json  # official NSE 2026 trading holidays (add 2027 when NSE publishes it)
data/sample_news.json  # SYNTHETIC headlines for demos/tests — not real news
```

## Roadmap

- [x] Module 1 — news ingestion, dedup, tagging, sentiment, daily signals
- [x] NSE holiday calendar in session assignment
- [x] Evaluation harness (accuracy / macro-F1 / confusion matrix)
- [x] Read API with per-score explanations
- [ ] Publish FinBERT vs lexicon numbers on Financial PhraseBank
- [ ] Module 2 — price features (returns, volatility, volume) + sentiment fusion model, walk-forward backtest
- [ ] Module 3 — FastAPI + web UI: stock search, pulse gauge, "why" with source links
- [ ] Public prediction log: every forecast timestamped before the outcome, scored automatically

## Notes

- `data/sample_news.json` is **synthetic** (headlines prefixed `[SAMPLE]`, `example.invalid` URLs) and exists only for demos and tests.
- Use only feeds and APIs whose terms allow your use. MarketPulse stores headlines and links, not article bodies.
- Nothing here is investment advice.

## License

MIT
