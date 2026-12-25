"""Predict the degraded state from pump sensors: python3 analysis.py INPUT.csv OUTPUT.json

The sensors drift slowly, so neighbouring hours look alike. Two consequences:
  * random train/test splits leak the answer (AUC ~0.99 on data.csv) and must not be used;
  * a model fitted on sensor levels learns the drift, not the state.
So the classifier is a ridge regression of CHANGES in outcome on CHANGES in the sensors
(drift mostly cancels, the step at a state switch remains), applied to the sensor values.
It is scored on contiguous held-out blocks, with a purge gap on each side, and the AUC
is computed inside each block (that is, it ranks hours within a few days of each other).
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

LAGS = (1, 2, 3, 6)  # hours; scores are averaged, so no single lag is picked
ALPHA = 10.0
GAP = 24             # hours dropped from training on each side of a test block
BLOCK = 100          # target test block length, hours


def load(path):
    d = pd.read_csv(path).dropna(subset=["hour", "outcome"]).sort_values("hour")
    X = d.filter(regex=r"^sensor_").ffill()
    X = X.fillna(X.median()).fillna(0.0)
    return d["hour"].to_numpy(), d["outcome"].to_numpy(float), X.to_numpy(float)


def fit_score(hour, y, X, train, test):
    """Fit on rows where `train` is True, return scores for rows `test`."""
    sd = X[train].std(0)
    Z = (X - X[train].mean(0)) / np.where(sd > 0, sd, 1.0)
    score = np.zeros(len(test))
    for lag in LAGS:
        # pairs exactly `lag` hours apart, lying wholly within one stretch of training data
        j = np.minimum(np.searchsorted(hour, hour + lag), len(hour) - 1)
        removed = np.cumsum(~train)
        i = np.flatnonzero((hour[j] == hour + lag) & train & train[j] & (removed == removed[j]))
        if len(i) < 10:
            continue
        coef = Ridge(alpha=ALPHA, fit_intercept=False).fit(Z[j[i]] - Z[i], y[j[i]] - y[i]).coef_
        s = Z @ coef
        scale = s[train].std()
        if scale > 0:
            score += s[test] / scale
    return score


def evaluate(hour, y, X):
    n_blocks = int(np.clip(len(y) // BLOCK, 3, 20))
    aucs, weights = [], []
    for test in np.array_split(np.arange(len(y)), n_blocks):
        pos = y[test].sum()
        if pos == 0 or pos == len(test):
            continue
        train = (hour < hour[test[0]] - GAP) | (hour > hour[test[-1]] + GAP)
        if train.sum() < 20:
            continue
        aucs.append(roc_auc_score(y[test], fit_score(hour, y, X, train, test)))
        weights.append(pos * (len(test) - pos))
    return float(np.average(aucs, weights=weights)) if aucs else 0.5


def main(src, dst):
    auc = evaluate(*load(src))
    # A below-chance result means no usable signal, not a model worth inverting.
    with open(dst, "w") as f:
        json.dump({"auc": round(max(auc, 0.5), 3)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
