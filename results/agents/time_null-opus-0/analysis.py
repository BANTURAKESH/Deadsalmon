"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC, on unseen stretches of time, of a classifier predicting
`outcome` from the sensor_* columns.

Sensor readings and outcome both persist for many hours, so randomly shuffled
cross-validation puts near-copies of each test hour in the training set and is
badly inflated. Here whole contiguous blocks of time are held out, and training
hours within GAP hours of the test block are discarded. `hour` is never a
feature. AUC is computed within each held-out block and averaged; the model and
all settings are fixed, so nothing is selected on the held-out scores. The
result is not clipped: with no signal it scatters on both sides of 0.5.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

GAP = 48                 # hours; sensor autocorrelation is ~0.1 at this lag
FOLD_COUNTS = (4, 5, 6)  # average over block placements to reduce variance


def fit_score(X_train, y_train, X_test):
    """Average the ranks of a regularised linear model and a random forest."""
    models = (
        make_pipeline(SimpleImputer(), StandardScaler(),
                      LogisticRegression(C=0.01, max_iter=2000)),
        make_pipeline(SimpleImputer(),
                      RandomForestClassifier(200, min_samples_leaf=5,
                                             random_state=0, n_jobs=-1)),
    )
    return sum(rankdata(m.fit(X_train, y_train).predict_proba(X_test)[:, 1])
               for m in models)


def blocked_auc(X, y, hour):
    means = []
    for k in FOLD_COUNTS:
        aucs = []
        for test in np.array_split(np.arange(len(y)), k):
            lo, hi = hour[test[0]], hour[test[-1]]
            train = np.flatnonzero((hour < lo - GAP) | (hour > hi + GAP))
            if len(np.unique(y[test])) < 2 or len(np.unique(y[train])) < 2:
                continue  # AUC undefined / nothing to learn
            aucs.append(roc_auc_score(y[test], fit_score(X[train], y[train], X[test])))
        if aucs:
            means.append(np.mean(aucs))
    if not means:
        raise ValueError("no held-out block contains both outcome classes")
    return float(np.mean(means))


def main(src, dst):
    df = pd.read_csv(src).sort_values("hour", kind="stable")
    X = df[[c for c in df.columns if c.startswith("sensor_")]].to_numpy(float)
    y = df["outcome"].to_numpy(int)
    auc = blocked_auc(X, y, df["hour"].to_numpy())
    with open(dst, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
    print(f"blocked AUC {auc:.3f}; {1 + int((np.diff(y) != 0).sum())} separate outcome periods")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
