"""FinBERT scorer (ProsusAI/finbert), loaded lazily.

Install extras first:  pip install -e ".[finbert]"
"""
from __future__ import annotations

from .base import SentimentResult, SentimentScorer

MODEL_ID = "ProsusAI/finbert"


class FinBertScorer(SentimentScorer):
    name = "finbert"

    def __init__(self, model_id: str = MODEL_ID, batch_size: int = 16, device: int | None = None):
        import torch  # noqa: F401  (fail fast if torch is missing)
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id)
        self.model.eval()
        self.batch_size = batch_size
        self.labels = [self.model.config.id2label[i].lower() for i in range(self.model.config.num_labels)]
        if device is not None:
            self.model.to(device)

    def score_batch(self, texts: list[str]) -> list[SentimentResult]:
        import torch

        results: list[SentimentResult] = []
        for start in range(0, len(texts), self.batch_size):
            chunk = texts[start : start + self.batch_size]
            enc = self.tokenizer(chunk, padding=True, truncation=True, max_length=128, return_tensors="pt")
            enc = {k: v.to(self.model.device) for k, v in enc.items()}
            with torch.no_grad():
                probs = torch.softmax(self.model(**enc).logits, dim=-1).cpu().tolist()
            for p in probs:
                by_label = dict(zip(self.labels, p))
                pos, neg = by_label.get("positive", 0.0), by_label.get("negative", 0.0)
                label = max(by_label, key=by_label.get)
                # Signed score = P(pos) - P(neg); confidence = top-class probability.
                results.append(SentimentResult(label=label, score=round(pos - neg, 4), confidence=round(max(p), 4)))
        return results
