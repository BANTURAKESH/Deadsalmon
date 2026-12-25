#!/usr/bin/env python3
"""Estimate sensor-only discrimination on later operating weeks."""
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
    if "outcome" not in df or "hour" not in df:
        raise ValueError("input must contain hour and outcome columns")
    sensor_cols = [c for c in df.columns if c.startswith("sensor_")]
    if not sensor_cols:
        raise ValueError("no sensor_* columns found")
    df = df.sort_values("hour", kind="mergesort").reset_index(drop=True)
    X = df[sensor_cols].replace([np.inf, -np.inf], np.nan).to_numpy(float)
    y = df["outcome"].to_numpy()
    # Hourly data: each held-out block is one operating week. Use all earlier
    # complete weeks for fitting, and score each available later week once.
    week = 168
    aucs = []
    weights = []
    for start in range(week, len(y), week):
        stop = min(start + week, len(y))
        train_y, test_y = y[:start], y[start:stop]
        if np.unique(train_y).size < 2 or np.unique(test_y).size < 2:
            continue
        # Strongly regularized linear models are appropriate for many noisy,
        # potentially correlated sensors and a short time series.
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=0.03, class_weight="balanced", max_iter=2000),
        )
        model.fit(X[:start], train_y)
        score = model.predict_proba(X[start:stop])[:, 1]
        aucs.append(roc_auc_score(test_y, score))
        weights.append(len(test_y))
    if not aucs:
        raise ValueError("not enough labeled weeks for a chronological AUC estimate")
    return float(np.average(aucs, weights=weights))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    result = {"auc": estimate(sys.argv[1])}
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
