# MarketPulse 📈

**News sentiment + price model for NSE stocks.** MarketPulse reads headlines from credible sources, scores them with FinBERT, turns them into one daily sentiment signal per stock, combines that with price features to forecast the next session's direction, and logs every forecast *before* the outcome is known, so its track record can't be faked.

> **Module 1** — news → sentiment signals · **Module 2** — prediction engine, walk-forward backtests, public forecast log · *Module 3 (next)* — website.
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

pytest -q                          # 35 tests
marketpulse demo                   # Module 2 end-to-end, offline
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


## Module 2 — Prediction engine

```
$ marketpulse demo            # offline, synthetic market with a planted news effect
SYNTHETIC market: 5 stocks x 500 days, planted sentiment effect=0.6

walk-forward, out-of-sample | 5 stocks | threshold=0.52 | costs=15.0 bps/side
model                n accuracy always-up    AUC  Brier strategy buy&hold Sharpe  max DD trades
logit:price-only  1800    0.498     0.502  0.469 0.2520   -17.1%     8.0%  -1.97  -21.9%    478
logit:price+sent  1800    0.533     0.502  0.571 0.2463    15.3%     8.0%   1.29   -5.6%    894
gbm:price-only    1800    0.513     0.502  0.522 0.2544    -7.5%     8.0%  -0.68  -12.5%    781
gbm:price+sent    1800    0.548     0.502  0.580 0.2490    33.2%     8.0%   2.53   -4.4%    780
```
*Synthetic data — these numbers show the pipeline works, not that it makes money on real stocks. Run `marketpulse backtest` on real prices for real numbers.*

| Piece | Design |
|---|---|
| **Features** | 7 price features (1/5/10-day returns, 10-day volatility, RSI-14, distance from 20-day MA, volume z-score) + 4 sentiment features (today, 3-day mean, change, log news count). Row *t* uses only data known at *t*'s 15:30 close |
| **Target** | Next session up or down (close *t+1* > close *t*) |
| **Models** | L2 logistic regression (interpretable, default) and histogram gradient boosting |
| **Validation** | Expanding-window walk-forward: 120-day warm-up, 21-day test blocks, 1-day embargo between train and test. Every reported number is out-of-sample |
| **Ablation** | Every backtest runs price-only vs price+sentiment, so the value of the news signal is measured, not assumed |
| **Trading rule** | Long when P(up) > 0.52, else cash. 15 bps charged per entry/exit (STT + brokerage + slippage). Equal-weight across stocks, compared with buy-and-hold |
| **Metrics** | Accuracy vs the always-up baseline, AUC, Brier score, return, Sharpe, max drawdown, trade count |
| **Explanations** | Each forecast stores its top 3 drivers (logistic coefficient × standardised feature), e.g. "today's news sentiment → up" |
| **Forecast log** | Append-only table. `predict` refuses to log a forecast for a session that has already closed and can never overwrite one; `score` attaches the realised return later |

### Leakage tests
Look-ahead bias is the most common way stock models fool their authors, so the test suite checks for it directly:
- **Future-shock test:** rewrite all prices after day *t* (×3); every feature on or before *t* must be identical.
- **Null-market test:** on a synthetic market with *no* signal, the model's AUC must stay at about 0.5. A leak would show up as an edge that can't exist.
- **Signal test:** with a planted news effect, price+sentiment must beat price-only by ≥ 0.03 AUC.
- **Out-of-sample test:** no prediction falls inside its own training window.

### Run on real data
```bash
pip install -e ".[prices]"
marketpulse prices fetch --tickers INFY WIPRO TCS HDFCBANK RELIANCE --start 2023-01-01
marketpulse run --source rss --feed-url "<feed>" --feed-name "Economic Times"   # build sentiment history
marketpulse backtest --model all
marketpulse predict          # after 15:30 IST: log tomorrow's forecasts
marketpulse score            # next day: attach outcomes
marketpulse track-record
```
Or load your own CSV: `marketpulse prices load --csv infy.csv --ticker INFY` (uses Adj Close when present).

New API endpoints: `GET /forecast/{ticker}` (latest forecast + drivers) and `GET /track-record` (every logged forecast and how it turned out).

> Honest caveat: a sentiment edge needs a long news history to measure. Free APIs only give a few weeks of past headlines, so a real-data backtest gets meaningful once the pipeline has been collecting daily for a few months, or with an archived news dataset.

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
├── prices.py       # OHLCV from CSV or Yahoo Finance
├── features.py     # leak-free price + sentiment features, next-day target
├── model.py        # logistic / GBM, walk-forward, per-forecast explanations
├── backtest.py     # classification + trading metrics net of costs
├── forecast.py     # append-only forecast log, scoring, track record
├── synthetic.py    # synthetic market for demos and leakage tests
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
- [x] Module 2 — price + sentiment features, walk-forward backtest, ablation, forecast log with explanations
- [ ] Publish FinBERT vs lexicon numbers on Financial PhraseBank
- [ ] Real-data backtest on NIFTY 50 once enough news history is collected
- [ ] Scheduled daily job (GitHub Actions cron): ingest → predict → score
- [ ] Module 3 — web UI on the existing API: stock search, pulse gauge, forecast + drivers, track-record page

## Notes

- `data/sample_news.json` is **synthetic** (headlines prefixed `[SAMPLE]`, `example.invalid` URLs) and exists only for demos and tests.
- Use only feeds and APIs whose terms allow your use. MarketPulse stores headlines and links, not article bodies.
- Nothing here is investment advice.

## License

MIT
