"""Command-line entry point.

  marketpulse run --source sample
  marketpulse run --source rss --feed-url URL --feed-name "Economic Times"
  marketpulse run --source finnhub --symbols RELIANCE.NS INFY.NS
  marketpulse signals [--ticker INFY]
  marketpulse evaluate Sentences_AllAgree.txt --scorer finbert
  marketpulse prices fetch --tickers INFY WIPRO --start 2023-01-01
  marketpulse backtest --model all
  marketpulse predict && marketpulse score && marketpulse track-record
  marketpulse demo                      # everything offline, on synthetic data
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from . import pipeline
from .sentiment import get_scorer
from .sources import FinnhubSource, JsonFileSource, RssSource
from .store import Store
from .tagger import TickerTagger

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample_news.json"


def _bar(score: float, width: int = 20) -> str:
    half = width // 2
    n = round(abs(score) * half)
    left = " " * half if score >= 0 else " " * (half - n) + "█" * n
    right = "█" * n + " " * (half - n) if score >= 0 else " " * half
    return f"[{left}|{right}]"


def cmd_run(args: argparse.Namespace) -> None:
    if args.source == "sample":
        sources = [JsonFileSource(args.file or SAMPLE)]
    elif args.source == "rss":
        sources = [RssSource(args.feed_url, args.feed_name)]
    else:
        sources = [FinnhubSource(args.symbols)]
    stats = pipeline.run(sources, get_scorer(args.scorer), TickerTagger.from_file(), Store(args.db))
    print(f"fetched={stats.fetched}  after_dedup={stats.after_dedup}  tagged={stats.tagged}  "
          f"new_saved={stats.new_saved}  signals={stats.signals}")


def cmd_signals(args: argparse.Namespace) -> None:
    rows = Store(args.db).signals(args.ticker)
    if not rows:
        print("no signals yet - run `marketpulse run` first")
        return
    print(f"{'session':<11} {'ticker':<11} {'score':>6}  {'pulse':<23} {'n':>2} {'+':>2} {'-':>2}  sources")
    for s in rows:
        print(f"{s.session:<11} {s.ticker:<11} {s.score:>+6.2f}  {_bar(s.score)} {s.n_articles:>2} "
              f"{s.n_positive:>2} {s.n_negative:>2}  {', '.join(s.top_sources)}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    from .evaluate import evaluate, load_labelled

    rows = load_labelled(args.data)
    scorer = get_scorer(args.scorer)
    print(f"scorer={scorer.name}  data={args.data}")
    print(evaluate(scorer, rows).format())


def cmd_prices(args: argparse.Namespace) -> None:
    from .prices import fetch_yahoo, load_csv

    store = Store(args.db)
    if args.action == "load":
        n = store.save_prices(args.ticker, load_csv(args.csv))
        print(f"{args.ticker.upper()}: {n} rows")
    else:
        for t in args.tickers:
            try:
                print(f"{t.upper()}: {store.save_prices(t, fetch_yahoo(t, args.start, args.end))} rows")
            except Exception as exc:
                print(f"{t.upper()}: failed ({exc})")


def _backtest(store: Store, models: list[str], threshold: float, cost_bps: float) -> None:
    from .backtest import format_reports, run_backtest
    from .features import ALL_FEATURES, PRICE_FEATURES, build_features
    from .model import walk_forward
    from .prices import price_frame

    df = build_features(price_frame(store), store.signals())
    if df.empty:
        print("no prices - run `marketpulse prices fetch|load` first")
        return
    reports = []
    for m in models:
        for label, feats in (("price-only", PRICE_FEATURES), ("price+sent", ALL_FEATURES)):
            preds = walk_forward(df, feats, m)
            reports.append(run_backtest(preds, f"{m}:{label}", threshold, cost_bps))
    tickers = df["ticker"].nunique()
    print(f"walk-forward, out-of-sample | {tickers} stocks | threshold={threshold} | costs={cost_bps} bps/side")
    print(format_reports(reports))


def cmd_backtest(args: argparse.Namespace) -> None:
    from .model import MODELS

    models = list(MODELS) if args.model == "all" else [args.model]
    _backtest(Store(args.db), models, args.threshold, args.cost_bps)


def cmd_predict(args: argparse.Namespace) -> None:
    from .forecast import predict_latest

    logged = predict_latest(Store(args.db), args.model)
    if not logged:
        print("nothing new to log (no prices, already logged, or next session already closed)")
    for p in logged:
        why = "; ".join(f"{d['label']} -> {d.get('direction', '?')}" for d in p["drivers"])
        print(f"{p['ticker']:<11} {p['for_session']}  P(up)={p['prob_up']:.2f}  because {why}")


def cmd_score(args: argparse.Namespace) -> None:
    from .forecast import score_predictions

    print(f"scored {score_predictions(Store(args.db))} predictions")


def cmd_track(args: argparse.Namespace) -> None:
    from .forecast import track_record

    tr = track_record(Store(args.db), args.ticker)
    print(f"total={tr['total']}  scored={tr['scored']}  pending={tr['pending']}  "
          f"accuracy={tr['accuracy']}  always-up={tr['always_up_accuracy']}  brier={tr['brier']}")


def cmd_demo(args: argparse.Namespace) -> None:
    from .synthetic import generate

    store = Store(args.db)
    prices, signals = generate(["SYN_A", "SYN_B", "SYN_C", "SYN_D", "SYN_E"], days=500, effect=args.effect)
    for t, g in prices.groupby("ticker"):
        store.save_prices(t, [{**r, "date": r["date"].date().isoformat()} for r in g.to_dict("records")])
    store.save_signals(signals)
    print(f"SYNTHETIC market: 5 stocks x 500 days, planted sentiment effect={args.effect}\n")
    _backtest(store, ["logit", "gbm"], 0.52, 15.0)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="marketpulse", description="News sentiment pipeline for NSE stocks")
    p.add_argument("--db", default="marketpulse.db")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="fetch, score and aggregate news")
    r.add_argument("--source", choices=["sample", "rss", "finnhub"], default="sample")
    r.add_argument("--scorer", choices=["auto", "finbert", "lexicon"], default="auto")
    r.add_argument("--file", help="JSON file for --source sample")
    r.add_argument("--feed-url")
    r.add_argument("--feed-name", default="rss")
    r.add_argument("--symbols", nargs="+", default=[])
    r.set_defaults(func=cmd_run)

    s = sub.add_parser("signals", help="show daily sentiment per ticker")
    s.add_argument("--ticker")
    s.set_defaults(func=cmd_signals)

    e = sub.add_parser("evaluate", help="accuracy / macro-F1 of a scorer on labelled data")
    e.add_argument("data", help="CSV (text,label) or Financial PhraseBank .txt (sentence@label)")
    e.add_argument("--scorer", choices=["auto", "finbert", "lexicon"], default="auto")
    e.set_defaults(func=cmd_evaluate)

    pr = sub.add_parser("prices", help="load daily prices")
    psub = pr.add_subparsers(dest="action", required=True)
    pl = psub.add_parser("load", help="from a CSV (Date, Close/Adj Close, Volume, ...)")
    pl.add_argument("--csv", required=True)
    pl.add_argument("--ticker", required=True)
    pf = psub.add_parser("fetch", help="from Yahoo Finance (needs .[prices] extra)")
    pf.add_argument("--tickers", nargs="+", required=True)
    pf.add_argument("--start", default="2023-01-01")
    pf.add_argument("--end")
    pr.set_defaults(func=cmd_prices)

    b = sub.add_parser("backtest", help="walk-forward backtest: price-only vs price+sentiment")
    b.add_argument("--model", choices=["logit", "gbm", "all"], default="all")
    b.add_argument("--threshold", type=float, default=0.52)
    b.add_argument("--cost-bps", type=float, default=15.0)
    b.set_defaults(func=cmd_backtest)

    pd_ = sub.add_parser("predict", help="log tomorrow's forecasts (timestamped, append-only)")
    pd_.add_argument("--model", choices=["logit", "gbm"], default="logit")
    pd_.set_defaults(func=cmd_predict)

    sc = sub.add_parser("score", help="attach realised outcomes to past forecasts")
    sc.set_defaults(func=cmd_score)

    tr = sub.add_parser("track-record", help="accuracy of logged forecasts")
    tr.add_argument("--ticker")
    tr.set_defaults(func=cmd_track)

    dm = sub.add_parser("demo", help="offline end-to-end demo on a synthetic market")
    dm.add_argument("--effect", type=float, default=0.6)
    dm.set_defaults(func=cmd_demo)

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    if args.cmd == "run" and args.source == "rss" and not args.feed_url:
        p.error("--feed-url is required for --source rss")
    if args.cmd == "run" and args.source == "finnhub" and not args.symbols:
        p.error("--symbols is required for --source finnhub")
    args.func(args)


if __name__ == "__main__":
    main()
