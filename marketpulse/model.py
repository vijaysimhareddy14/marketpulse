"""Direction model, walk-forward validation and per-forecast explanations."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_LABELS, labelled

MODELS = ("logit", "gbm")


def make_model(name: str = "logit", seed: int = 0) -> Pipeline:
    if name == "logit":
        # Strong L2 penalty: daily returns are mostly noise, so keep the model humble.
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))
    if name == "gbm":
        return make_pipeline(HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=40,
            l2_regularization=1.0, random_state=seed))
    raise ValueError(f"unknown model {name!r}; choose from {MODELS}")


def walk_forward(df: pd.DataFrame, features: list[str], model: str = "logit",
                 min_train_days: int = 120, step_days: int = 21, embargo_days: int = 1) -> pd.DataFrame:
    """Expanding-window, out-of-sample predictions.

    Dates are split into consecutive test blocks of `step_days`. Each block is
    predicted by a model fit only on rows dated at least `embargo_days` trading
    days before the block starts, so no training label overlaps the test period.
    Returns one row per (ticker, date) in the test blocks with prob_up.
    """
    data = labelled(df, features)
    dates = np.sort(data["date"].unique())
    if len(dates) <= min_train_days:
        raise ValueError(f"need more than {min_train_days} labelled days, have {len(dates)}")
    out = []
    for start in range(min_train_days, len(dates), step_days):
        test_dates = dates[start : start + step_days]
        train_cut = dates[start - embargo_days]
        train = data[data["date"] < train_cut]
        test = data[data["date"].isin(test_dates)]
        if train["target"].nunique() < 2 or test.empty:
            continue
        m = make_model(model).fit(train[features], train["target"].astype(int))
        prob = m.predict_proba(test[features])[:, 1]
        out.append(test[["ticker", "date", "next_return", "target"]].assign(prob_up=prob))
    return pd.concat(out, ignore_index=True)


def fit_full(df: pd.DataFrame, features: list[str], model: str = "logit") -> Pipeline:
    data = labelled(df, features)
    return make_model(model).fit(data[features], data["target"].astype(int))


def explain(pipe: Pipeline, row: pd.Series, features: list[str], top: int = 3) -> list[dict]:
    """Top feature contributions to the log-odds (logistic model only).

    contribution_i = coef_i * standardised(x_i): positive pushes towards 'up'.
    For non-linear models, returns the raw feature values without attribution.
    """
    last = pipe[-1]
    if isinstance(last, LogisticRegression):
        z = pipe[0].transform(row[features].to_frame().T.astype(float))[0]
        contrib = last.coef_[0] * z
        order = np.argsort(-np.abs(contrib))[:top]
        return [{"feature": features[i], "label": FEATURE_LABELS.get(features[i], features[i]),
                 "value": round(float(row[features[i]]), 4), "effect": round(float(contrib[i]), 4),
                 "direction": "up" if contrib[i] > 0 else "down"} for i in order]
    return [{"feature": f, "label": FEATURE_LABELS.get(f, f), "value": round(float(row[f]), 4)}
            for f in features[:top]]
