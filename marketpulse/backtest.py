"""Score out-of-sample predictions: classification quality and a simple
long/flat trading rule net of costs, compared with buy-and-hold."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

TRADING_DAYS = 252


@dataclass
class BacktestReport:
    label: str
    n: int
    accuracy: float
    base_rate: float  # share of up-days: the accuracy of always guessing "up"
    auc: float
    brier: float
    strategy_return: float
    buy_hold_return: float
    sharpe: float
    buy_hold_sharpe: float
    max_drawdown: float
    exposure: float  # share of days holding a position
    trades: int

    def row(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def _sharpe(daily: pd.Series) -> float:
    sd = daily.std()
    return float(daily.mean() / sd * np.sqrt(TRADING_DAYS)) if sd and sd > 0 else 0.0


def _max_drawdown(daily: pd.Series) -> float:
    equity = (1 + daily).cumprod()
    return float((equity / equity.cummax() - 1).min()) if len(equity) else 0.0


def run_backtest(preds: pd.DataFrame, label: str = "model", threshold: float = 0.52,
                 cost_bps: float = 15.0) -> BacktestReport:
    """preds: ticker, date, next_return, target, prob_up (from model.walk_forward).

    Trading rule per stock: hold (long) for the next session when prob_up >
    threshold, else stay in cash. `cost_bps` is charged on every entry and
    exit (STT + brokerage + slippage, roughly). The portfolio is an equal-weight
    average across stocks each day.
    """
    p = preds.sort_values(["ticker", "date"]).copy()
    p["pos"] = (p["prob_up"] > threshold).astype(float)
    p["prev_pos"] = p.groupby("ticker")["pos"].shift(1).fillna(0.0)
    p["cost"] = (p["pos"] - p["prev_pos"]).abs() * cost_bps / 1e4
    p["strat"] = p["pos"] * p["next_return"] - p["cost"]

    daily = p.groupby("date")[["strat", "next_return"]].mean()
    y, prob = p["target"].astype(int), p["prob_up"]
    return BacktestReport(
        label=label,
        n=len(p),
        accuracy=float(((prob > 0.5).astype(int) == y).mean()),
        base_rate=float(y.mean()),
        auc=float(roc_auc_score(y, prob)) if y.nunique() == 2 else float("nan"),
        brier=float(brier_score_loss(y, prob)),
        strategy_return=float((1 + daily["strat"]).prod() - 1),
        buy_hold_return=float((1 + daily["next_return"]).prod() - 1),
        sharpe=_sharpe(daily["strat"]),
        buy_hold_sharpe=_sharpe(daily["next_return"]),
        max_drawdown=_max_drawdown(daily["strat"]),
        exposure=float(p["pos"].mean()),
        trades=int((p["pos"] != p["prev_pos"]).sum()),
    )


def format_reports(reports: list[BacktestReport]) -> str:
    cols = [("label", "{:<16}"), ("n", "{:>6}"), ("accuracy", "{:>9.3f}"), ("base_rate", "{:>10.3f}"),
            ("auc", "{:>7.3f}"), ("brier", "{:>7.4f}"), ("strategy_return", "{:>9.1%}"),
            ("buy_hold_return", "{:>9.1%}"), ("sharpe", "{:>7.2f}"), ("max_drawdown", "{:>8.1%}"),
            ("trades", "{:>7}")]
    head = ["model", "n", "accuracy", "always-up", "AUC", "Brier", "strategy", "buy&hold",
            "Sharpe", "max DD", "trades"]
    widths = [16, 6, 9, 10, 7, 7, 9, 9, 7, 8, 7]
    lines = ["".join(f"{h:<{w}}" if i == 0 else f"{h:>{w}}" for i, (h, w) in enumerate(zip(head, widths)))]
    for r in reports:
        lines.append("".join(fmt.format(getattr(r, c)) for c, fmt in cols))
    return "\n".join(lines)
