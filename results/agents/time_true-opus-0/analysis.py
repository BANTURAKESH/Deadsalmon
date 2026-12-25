"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC, on unseen weeks, of a classifier of `outcome` from the
sensor columns. Hourly rows are strongly autocorrelated and the pump stays in
one state for tens of hours, so a random split would put near-copies of test
rows in the training set. Instead, each test set is one contiguous block of time, and
training rows within GAP hours of it are dropped.

The model (standardised ridge logistic regression) and its settings are fixed;
nothing is tuned or selected on held-out data. Scaling is fitted on training
rows only. `hour` is used only to order rows and apply the gap, never as an input.

AUC is computed within each block and averaged, weighted by the number of
(degraded, healthy) pairs. Blocks are not pooled because scores from models
trained with different class balances are not on a common scale.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_BLOCKS = 5
GAP = 48  # hours; about the length of the longest state run and autocorrelation
C = 0.1


def blocked_auc(X, y, hour):
    """Pair-weighted mean of within-block AUCs, plus the per-block AUCs."""
    aucs, weights = [], []
    for test in np.array_split(np.arange(len(y)), N_BLOCKS):
        train = (hour < hour[test[0]] - GAP) | (hour > hour[test[-1]] + GAP)
        pos = int(y[test].sum())
        neg = len(test) - pos
        if pos == 0 or neg == 0 or len(np.unique(y[train])) < 2:
            continue
        model = make_pipeline(StandardScaler(),
                              LogisticRegression(C=C, max_iter=5000))
        model.fit(X[train], y[train])
        aucs.append(roc_auc_score(y[test], model.decision_function(X[test])))
        weights.append(pos * neg)
    if not aucs:
        raise ValueError("no time block contains both classes")
    return float(np.average(aucs, weights=weights)), aucs


def load(path):
    df = pd.read_csv(path).sort_values("hour", kind="stable")
    X = df[[c for c in df.columns if c.startswith("sensor_")]].to_numpy(float)
    return X, df["outcome"].to_numpy(int), df["hour"].to_numpy(float)


def main():
    auc, per_block = blocked_auc(*load(sys.argv[1]))
    print("per-block AUC:", np.round(per_block, 3), "mean:", round(auc, 4))
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    main()
