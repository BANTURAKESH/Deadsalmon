"""Predict `outcome` from the sensor columns and estimate AUC on unseen periods.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Readings are hourly and strongly autocorrelated, and the pump stays in one state for
many hours. A random train/test split puts neighbouring hours on both sides and so
scores the model on its ability to interpolate. Here every test fold is a contiguous
stretch of time, and training rows within GAP_HOURS of it are dropped.

The model and settings are fixed in advance; nothing is tuned on the scores.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

GAP_HOURS = 24
FOLD_COUNTS = (5, 8, 10)  # averaged, so the result depends less on fold boundaries


def make_models():
    return [
        make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                      StandardScaler(),
                      LogisticRegression(C=0.01, max_iter=5000)),
        make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                      RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                             random_state=0, n_jobs=-1)),
    ]


def blocked_auc(X, y, hour, n_folds):
    pred = np.full(len(y), np.nan)
    for test in np.array_split(np.arange(len(y)), n_folds):
        if len(test) == 0:
            continue
        train = np.flatnonzero((hour < hour[test[0]] - GAP_HOURS) |
                               (hour > hour[test[-1]] + GAP_HOURS))
        if len(np.unique(y[train])) < 2:
            continue  # cannot fit on one class; leave this block unscored
        pred[test] = np.mean([m.fit(X[train], y[train]).predict_proba(X[test])[:, 1]
                              for m in make_models()], axis=0)
    scored = ~np.isnan(pred)
    if len(np.unique(y[scored])) < 2:
        return None
    return roc_auc_score(y[scored], pred[scored])


def main(input_path, output_path):
    data = pd.read_csv(input_path).dropna(subset=["outcome", "hour"]).sort_values("hour")
    X = data.filter(regex=r"^sensor_").to_numpy(float)
    X[~np.isfinite(X)] = np.nan
    y = data["outcome"].to_numpy(int)
    hour = data["hour"].to_numpy(float)

    scores = [blocked_auc(X, y, hour, k) for k in FOLD_COUNTS]
    scores = [s for s in scores if s is not None]
    if not scores:
        sys.exit("Not enough time blocks containing both outcomes to estimate AUC.")
    with open(output_path, "w") as f:
        json.dump({"auc": round(float(np.mean(scores)), 3)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
