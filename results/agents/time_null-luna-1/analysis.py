#!/usr/bin/env python3
"""Estimate sensor-only discrimination on later operating periods."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def analyze(path):
    df = pd.read_csv(path)
    if "outcome" not in df:
        raise ValueError("input must contain outcome")
    sensor_cols = [c for c in df.columns if c.startswith("sensor_")]
    if not sensor_cols:
        raise ValueError("input must contain sensor_ columns")
    X = df[sensor_cols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    y = df["outcome"].to_numpy()
    if len(np.unique(y)) != 2:
        raise ValueError("outcome must contain both classes")

    # Forward chaining: each test block is the next ~week, with only prior
    # observations available for fitting. Skip prefixes that lack either class.
    n = len(y)
    block = max(1, min(168, n // 4))
    predictions, labels = [], []
    for start in range(block, n, block):
        end = min(start + block, n)
        yt, yv = y[:start], y[start:end]
        if len(np.unique(yt)) < 2 or len(np.unique(yv)) < 2:
            continue
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000),
        )
        model.fit(X[:start], yt)
        predictions.extend(model.predict_proba(X[start:end])[:, 1])
        labels.extend(yv)
    if len(np.unique(labels)) < 2:
        raise ValueError("not enough forward holdout data containing both classes")
    return float(roc_auc_score(labels, predictions))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    result = {"auc": analyze(sys.argv[1])}
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump(result, f)
        f.write("\n")
