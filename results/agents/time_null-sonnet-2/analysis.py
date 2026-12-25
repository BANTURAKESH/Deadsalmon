"""Predict the degraded state from sensor readings and estimate AUC on unseen time periods.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Hourly readings are strongly autocorrelated, so random train/test splits put near-identical
neighbouring hours on both sides and give a badly inflated AUC. Every split here is a
contiguous block of time:
  * outer evaluation: train on the past only, leave a 24 h gap, test on the next 50 h;
  * model choice (number of shared factors removed, number of sensors): contiguous blocks
    inside the outer training data only.
The reported AUC is the average within-test-window AUC, weighted by window length.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

GAP = 24
TEST = 50
FACTORS = (0, 5, 8, 10, 15)   # principal components (shared operating drift) removed
N_SENSORS = (10, 30, None)    # None = all sensors
C = 0.01


def prepare(X, train, k):
    """Standardise and remove k shared factors, all fitted on the training hours."""
    mean, std = X[train].mean(0), X[train].std(0) + 1e-9
    Z = (X - mean) / std
    if k:
        pca = PCA(k, svd_solver="full").fit(Z[train])
        Z = Z - pca.inverse_transform(pca.transform(Z))
        Z = Z / (Z[train].std(0) + 1e-9)
    return Z


def predict(Z, y, train, test, m):
    """Pick m sensors by within-period association with y, then ridge logistic regression."""
    cols = np.arange(Z.shape[1])
    if m is not None and m < len(cols):
        score = 0.0
        for block in np.array_split(train, max(1, len(train) // 80)):
            score = score + (Z[block] - Z[block].mean(0)).T @ (y[block] - y[block].mean())
        cols = np.argsort(np.abs(score))[::-1][:m]
    model = LogisticRegression(C=C, max_iter=3000).fit(Z[np.ix_(train, cols)], y[train])
    return model.decision_function(Z[np.ix_(test, cols)])


def mean_auc(results):
    """Average of per-window AUCs, weighted by window length; None if none is scorable."""
    scored = [(roc_auc_score(t, p), len(t)) for t, p in results if 0 < t.sum() < len(t)]
    if not scored:
        return None
    auc, weight = zip(*scored)
    return float(np.average(auc, weights=weight))


def choose(X, y, train):
    """Choose (factors, sensors) by blocked cross-validation inside the training hours."""
    results = {(k, m): [] for k in FACTORS for m in N_SENSORS}
    for block in np.array_split(train, 4):
        inner = train[(train < block[0] - GAP) | (train > block[-1] + GAP)]
        if len(np.unique(y[inner])) < 2:
            continue
        for k in FACTORS:
            Z = prepare(X, inner, min(k, len(inner) - 1, X.shape[1] - 1))
            for m in N_SENSORS:
                results[k, m].append((y[block], predict(Z, y, inner, block, m)))
    scores = {key: mean_auc(r) for key, r in results.items()}
    return max(scores, key=lambda key: -1 if scores[key] is None else scores[key])


def evaluate(X, y):
    n = len(y)
    idx = np.arange(n)
    results = []
    for start in range(n // 3, n, TEST):
        train, test = idx[: max(0, start - GAP)], idx[start : start + TEST]
        if len(np.unique(y[train])) < 2:
            continue
        k, m = choose(X, y, train)
        Z = prepare(X, train, min(k, len(train) - 1, X.shape[1] - 1))
        results.append((y[test], predict(Z, y, train, test, m)))
    return mean_auc(results)


def load(path):
    data = pd.read_csv(path).sort_values("hour")
    sensors = data.filter(like="sensor_")
    sensors = sensors.ffill().fillna(0.0)  # forward fill only: no look-ahead
    keep = data["outcome"].notna().to_numpy()
    return sensors.to_numpy(float)[keep], data["outcome"].to_numpy()[keep].astype(int)


def main():
    X, y = load(sys.argv[1])
    auc = evaluate(X, y)
    if auc is None:
        raise SystemExit("No test window contains both states; AUC cannot be estimated.")
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
    print("AUC on later, unseen time windows: %.3f" % auc)


if __name__ == "__main__":
    main()
