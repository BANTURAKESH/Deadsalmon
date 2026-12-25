#!/usr/bin/env python3
"""Estimate sensor discrimination on later operating periods."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def estimate(path):
    df = pd.read_csv(path)
    if "outcome" not in df:
        raise ValueError("input must contain outcome")
    sensors = [c for c in df.columns if c.startswith("sensor_")]
    if not sensors:
        raise ValueError("input must contain sensor_ columns")
    y = df["outcome"].to_numpy()
    X = df[sensors].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    n = len(y)
    # Expanding-window validation: every scored row occurs after its training data.
    # Multiple adjacent future blocks reduce dependence on any one cutoff.
    start = max(100, n // 2)
    edges = np.linspace(start, n, 6, dtype=int)
    truth, scores = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a or len(np.unique(y[:a])) < 2 or len(np.unique(y[a:b])) < 2:
            continue
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=0.1, class_weight="balanced", max_iter=1500),
        )
        model.fit(X[:a], y[:a])
        scores.extend(model.predict_proba(X[a:b])[:, 1])
        truth.extend(y[a:b])
    if len(truth) == 0 or len(np.unique(truth)) < 2:
        raise ValueError("not enough both-class observations in future validation blocks")
    return float(roc_auc_score(truth, scores))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")
