"""Command-line entry point.

  marketpulse run --source sample
  marketpulse run --source rss --feed-url URL --feed-name "Economic Times"
  marketpulse run --source finnhub --symbols RELIANCE.NS INFY.NS
  marketpulse signals [--ticker INFY]
  marketpulse evaluate Sentences_AllAgree.txt --scorer finbert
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

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    if args.cmd == "run" and args.source == "rss" and not args.feed_url:
        p.error("--feed-url is required for --source rss")
    if args.cmd == "run" and args.source == "finnhub" and not args.symbols:
        p.error("--symbols is required for --source finnhub")
    args.func(args)


if __name__ == "__main__":
    main()
