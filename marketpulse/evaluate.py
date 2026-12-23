"""Measure a sentiment scorer against labelled data.

Accepts either
  * a CSV with `text` and `label` columns (labels: positive/negative/neutral), or
  * Financial PhraseBank's raw format, one `sentence@label` per line
    (e.g. Sentences_AllAgree.txt, latin-1 encoded).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from .sentiment import SentimentScorer

LABELS = ("negative", "neutral", "positive")


@dataclass
class EvalReport:
    n: int
    accuracy: float
    macro_f1: float
    per_class: dict[str, dict[str, float]]  # label -> precision/recall/f1/support
    confusion: dict[str, dict[str, int]]  # true -> predicted -> count

    def format(self) -> str:
        lines = [f"n={self.n}  accuracy={self.accuracy:.3f}  macro_f1={self.macro_f1:.3f}", "",
                 f"{'class':<10}{'precision':>10}{'recall':>9}{'f1':>7}{'support':>9}"]
        for lab in LABELS:
            m = self.per_class[lab]
            lines.append(f"{lab:<10}{m['precision']:>10.3f}{m['recall']:>9.3f}{m['f1']:>7.3f}{int(m['support']):>9}")
        lines += ["", "confusion (rows=true, cols=pred)", " " * 10 + "".join(f"{l[:3]:>6}" for l in LABELS)]
        for t in LABELS:
            lines.append(f"{t:<10}" + "".join(f"{self.confusion[t][p]:>6}" for p in LABELS))
        return "\n".join(lines)


def load_labelled(path: str | Path) -> list[tuple[str, str]]:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8", newline="") as f:
            rows = [(r["text"], r["label"].strip().lower()) for r in csv.DictReader(f)]
    else:  # PhraseBank: "sentence@label"
        rows = []
        for line in path.read_text(encoding="latin-1").splitlines():
            if "@" in line:
                text, label = line.rsplit("@", 1)
                rows.append((text.strip(), label.strip().lower()))
    bad = {lab for _, lab in rows} - set(LABELS)
    if bad:
        raise ValueError(f"unknown labels {sorted(bad)}; expected {LABELS}")
    return rows


def compute_metrics(y_true: list[str], y_pred: list[str]) -> EvalReport:
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty and equal length")
    confusion = {t: {p: 0 for p in LABELS} for t in LABELS}
    for t, p in zip(y_true, y_pred):
        confusion[t][p] += 1
    per_class = {}
    for lab in LABELS:
        tp = confusion[lab][lab]
        fp = sum(confusion[t][lab] for t in LABELS if t != lab)
        fn = sum(confusion[lab][p] for p in LABELS if p != lab)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[lab] = {"precision": prec, "recall": rec, "f1": f1, "support": float(tp + fn)}
    accuracy = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)
    present = [lab for lab in LABELS if per_class[lab]["support"] > 0]
    macro_f1 = sum(per_class[lab]["f1"] for lab in present) / len(present)
    return EvalReport(len(y_true), accuracy, macro_f1, per_class, confusion)


def evaluate(scorer: SentimentScorer, rows: list[tuple[str, str]]) -> EvalReport:
    preds = [r.label for r in scorer.score_batch([t for t, _ in rows])]
    return compute_metrics([lab for _, lab in rows], preds)
