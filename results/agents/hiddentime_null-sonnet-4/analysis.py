"""Predict `outcome` from sensor columns; estimate AUC on unseen stretches of operation.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The sensors drift slowly, so readings taken close in time look alike and share the
same outcome. Random cross-validation then scores a model on its ability to look up
a neighbouring moment, not to recognise degradation. The file has no time column and
its rows may be shuffled, so the order is rebuilt from the sensors (spectral ordering
of a nearest-neighbour graph). Whole contiguous stretches are held out, with a buffer
on each side. If the data shows no such structure, ordinary stratified CV is used.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components, laplacian
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

NEIGHBOURS = 8
# Median nearest-neighbour squared distance / median pairwise squared distance.
# Independent rows give a ratio well above this; slowly drifting rows fall far below.
STRUCTURE_THRESHOLD = 0.4
FOLD_COUNTS = (5, 8, 10)
BUFFER_FRACTION = 0.033  # rows dropped from training on each side of a held-out block


def recover_order(X):
    """Return (row order, structure ratio)."""
    Z = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(X))
    D = cdist(Z, Z, "sqeuclidean")
    pairwise = np.median(D[np.triu_indices_from(D, 1)])
    np.fill_diagonal(D, np.inf)
    ratio = float(np.median(D.min(axis=1)) / pairwise)
    nearest = np.argsort(D, axis=1)[:, :NEIGHBOURS]
    A = np.zeros_like(D)
    A[np.arange(len(D))[:, None], nearest] = 1
    A = np.maximum(A, A.T)
    # Order each connected component by its Fiedler vector, one component after another.
    _, labels = connected_components(A, directed=False)
    order = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        if len(idx) > 2:
            _, vec = np.linalg.eigh(laplacian(A[np.ix_(idx, idx)]))
            idx = idx[np.argsort(vec[:, 1])]
        order.extend(idx)
    return np.array(order), ratio


def fit_predict(X, y, train, test):
    """Average of a regularised linear model and a tree ensemble."""
    if len(np.unique(y[train])) < 2:
        return np.full(len(test), y[train].mean())
    models = [
        make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                      LogisticRegression(C=0.01, max_iter=5000)),
        make_pipeline(SimpleImputer(strategy="median"),
                      ExtraTreesClassifier(n_estimators=200, min_samples_leaf=3,
                                           random_state=0, n_jobs=-1)),
    ]
    return np.mean([m.fit(X[train], y[train]).predict_proba(X[test])[:, 1] for m in models], axis=0)


def blocked_auc(X, y, k, buffer):
    """Pooled AUC with contiguous test blocks. X and y must already be in time order."""
    n = len(y)
    pred = np.zeros(n)
    for test in np.array_split(np.arange(n), k):
        train = np.r_[0:max(0, test[0] - buffer), min(n, test[-1] + 1 + buffer):n]
        pred[test] = fit_predict(X, y, train, test)
    return roc_auc_score(y, pred)


def random_auc(X, y, seed):
    pred = np.zeros(len(y))
    for train, test in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        pred[test] = fit_predict(X, y, train, test)
    return roc_auc_score(y, pred)


def main(input_path, output_path):
    data = pd.read_csv(input_path).dropna(subset=["outcome"])
    y = data["outcome"].to_numpy().astype(int)
    X = data.filter(like="sensor_").to_numpy(dtype=float)

    order, ratio = recover_order(X)
    if ratio < STRUCTURE_THRESHOLD:
        buffer = max(1, round(BUFFER_FRACTION * len(y)))
        scores = [blocked_auc(X[order], y[order], k, buffer) for k in FOLD_COUNTS]
        method = "blocked CV on recovered time order"
    else:
        scores = [random_auc(X, y, s) for s in range(3)]
        method = "stratified random CV"
    auc = float(np.mean(scores))

    print(f"structure ratio {ratio:.3f}; {method}; AUCs {np.round(scores, 3)}; mean {auc:.3f}")
    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
