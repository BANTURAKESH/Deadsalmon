"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

The rows are a shuffled, slowly drifting time series and `outcome` comes in long
blocks, so random CV leaks: each test row has near-duplicate neighbours in time
in the training set. This script
  1. recovers the time order from the sensors alone (spectral seriation; no labels),
  2. measures how long readings stay correlated and uses that as a purge gap,
  3. scores a ridge logistic regression on contiguous held-out blocks, dropping
     training rows within the gap on either side. AUC is averaged over block counts.
It also prints a circular-shift permutation test, which preserves autocorrelation.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FOLDS = (5, 6, 8, 10, 12)


def recover_order(Z, k=8):
    """Order rows by the Fiedler vector of the k-nearest-neighbour graph."""
    n = len(Z)
    D = squareform(pdist(Z))
    np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, axis=1)[:, :k]
    A = np.zeros((n, n))
    A[np.arange(n)[:, None], nn] = 1
    A = np.maximum(A, A.T) + 1e-6  # tiny constant keeps the graph connected
    np.fill_diagonal(A, 0)
    deg = A.sum(1)
    s = np.sqrt(np.outer(deg, deg))
    vec = np.linalg.eigh(np.eye(n) - A / s)[1][:, 1]
    return np.argsort(vec / np.sqrt(deg), kind="stable")


def purge_gap(Z, level=0.1):
    """First lag at which the mean correlation between readings is below level."""
    C = np.corrcoef(Z)
    cap = len(Z) // 8
    for lag in range(1, cap):
        if np.diagonal(C, lag).mean() < level:
            return lag
    return cap


def blocked_auc(X, y, gap, folds=FOLDS):
    n = len(y)
    idx = np.arange(n)
    aucs = []
    for K in folds:
        edges = np.linspace(0, n, K + 1).astype(int)
        p = np.full(n, np.nan)
        for a, b in zip(edges[:-1], edges[1:]):
            tr = (idx < a - gap) | (idx >= b + gap)
            if len(np.unique(y[tr])) < 2:
                continue
            m = make_pipeline(StandardScaler(),
                              LogisticRegression(C=0.01, max_iter=1000))
            p[a:b] = m.fit(X[tr], y[tr]).predict_proba(X[a:b])[:, 1]
        ok = ~np.isnan(p)
        if len(np.unique(y[ok])) == 2:
            aucs.append(roc_auc_score(y[ok], p[ok]))
    return float(np.mean(aucs)) if aucs else 0.5


def load(path):
    df = pd.read_csv(path)
    X = df[[c for c in df.columns if c.startswith("sensor_")]]
    X = X.fillna(X.median()).to_numpy(float)
    y = df["outcome"].to_numpy(int)
    return X, y


def prepare(X, y):
    sd = X.std(0)
    Z = (X - X.mean(0)) / np.where(sd > 0, sd, 1)
    o = recover_order(Z)
    return X[o], y[o], purge_gap(Z[o])


def main(src, dst):
    X, y, gap = prepare(*load(src))
    auc = blocked_auc(X, y, gap)
    with open(dst, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
    n = len(y)
    shifts = np.linspace(n // 20, n - n // 20, 60).astype(int)
    null = np.array([blocked_auc(X, np.roll(y, s), gap) for s in shifts])
    pval = (1 + (null >= auc).sum()) / (1 + len(null))
    print(f"AUC {auc:.3f}; purge gap {gap}; {1 + (np.diff(y) != 0).sum()} label runs; "
          f"shift null {null.mean():.3f} +/- {null.std():.3f}; p={pval:.3f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
