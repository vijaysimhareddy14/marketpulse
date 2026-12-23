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
| **Aggregate** | News at/after 15:30 IST or on weekends rolls to the next trading session | **Prevents look-ahead bias** when this signal is later joined with prices |
| **Store** | SQLite, idempotent inserts keyed on URL hash | Safe to run on a schedule |

## Quick start

```bash
git clone https://github.com/vijaysimhareddy14/marketpulse.git
cd marketpulse
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # lexicon scorer only (light)
pip install -e ".[dev,finbert]"    # + FinBERT (downloads ~440 MB model on first run)

pytest -q                          # 15 tests
marketpulse run --source sample    # offline demo
marketpulse signals --ticker INFY
```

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
└── cli.py
data/tickers.json   # NIFTY-heavyweight alias universe (15 stocks, easy to extend)
data/sample_news.json  # SYNTHETIC headlines for demos/tests — not real news
```

## Roadmap

- [x] Module 1 — news ingestion, dedup, tagging, sentiment, daily signals
- [ ] Evaluate FinBERT vs lexicon on Financial PhraseBank (accuracy / macro-F1)
- [ ] NSE holiday calendar in session assignment
- [ ] Module 2 — price features (returns, volatility, volume) + sentiment fusion model, walk-forward backtest
- [ ] Module 3 — FastAPI + web UI: stock search, pulse gauge, "why" with source links
- [ ] Public prediction log: every forecast timestamped before the outcome, scored automatically

## Notes

- `data/sample_news.json` is **synthetic** (headlines prefixed `[SAMPLE]`, `example.invalid` URLs) and exists only for demos and tests.
- Use only feeds and APIs whose terms allow your use. MarketPulse stores headlines and links, not article bodies.
- Nothing here is investment advice.

## License

MIT
