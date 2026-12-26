#!/usr/bin/env python3
"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC, on mice not seen in training, of a classifier predicting
`outcome` from protein levels.

The file has no mouse ID, but the rows are repeated measurements (15 per mouse).
Splitting rows at random puts replicates of one mouse in both train and test and
inflates the AUC. So we (1) recover the mice from the features alone (the outcome
is never used), and (2) cross-validate holding out whole mice.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROWS_PER_MOUSE = 15
FOLDS = 5
REPEATS = 20


def ward(Z, k):
    return AgglomerativeClustering(k, linkage="ward").fit_predict(Z)


def whiten_within(X, g, shrink=0.05):
    """Rescale so that within-group (replicate) variation is spherical."""
    R = X - pd.DataFrame(X).groupby(g).transform("mean").values
    C = R.T @ R / max(len(X) - len(np.unique(g)), 1)
    C = (1 - shrink) * C + shrink * np.eye(len(C)) * np.trace(C) / len(C)
    w, V = np.linalg.eigh(C)
    return X @ V / np.sqrt(w)


def balance(Z, g):
    """K-means-style refinement with at most ROWS_PER_MOUSE rows per group."""
    for _ in range(40):
        c = pd.DataFrame(Z).groupby(g).mean().values
        D = (Z ** 2).sum(1)[:, None] + (c ** 2).sum(1) - 2 * Z @ c.T
        slots = np.repeat(np.arange(len(c)), ROWS_PER_MOUSE)
        new = slots[linear_sum_assignment(D[:, slots])[1]]
        new = np.unique(new, return_inverse=True)[1]
        if np.array_equal(new, g):
            break
        g = new
    return g


def recover_mice(F):
    """Group rows into mice using features only."""
    n = len(F)
    k = int(np.ceil(n / ROWS_PER_MOUSE))
    X = np.log(F.clip(lower=0.02))
    X = StandardScaler().fit_transform(X.fillna(X.median()))
    X = np.clip(X, -5, 5)
    Z = PCA(n_components=min(40, n - 1, X.shape[1]), whiten=True,
            random_state=0).fit_transform(X)
    # Start with small, pure clusters (technical replicates), learn what replicate
    # noise looks like, then merge down to one cluster per mouse.
    g = ward(Z, max(n // 6, k))
    for mult in (2.0, 1.67, 1.33, 1.17, 1.0, 1.0):
        g = ward(whiten_within(X, g), max(int(mult * k), k))
    for _ in range(15):
        W = whiten_within(X, g)
        new = balance(W, ward(W, k))
        if len(np.unique(np.c_[g, new], axis=0)) == len(np.unique(g)) == len(np.unique(new)):
            break
        g = new
    return new


def make_model():
    # Fixed in advance, not chosen for its score.
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000))


def grouped_auc(X, y, g, repeats=REPEATS):
    """Mean within-fold AUC. (Pooling scores over folds biases AUC below 0.5 under no signal.)"""
    aucs = []
    for seed in range(repeats):
        cv = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed)
        for tr, te in cv.split(X, y, g):
            if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
                continue
            m = make_model().fit(X[tr], y[tr])
            aucs.append(roc_auc_score(y[te], m.decision_function(X[te])))
    return float(np.mean(aucs))


def main(inp, out):
    d = pd.read_csv(inp)
    F = d[[c for c in d.columns if c.startswith("feature_")]].astype(float)
    y = d["outcome"].astype(int).values
    g = recover_mice(F)
    X = np.log(F.clip(lower=0.02)).values
    auc = grouped_auc(X, y, g)
    print(f"{len(F)} rows, {len(np.unique(g))} recovered mice, AUC on held-out mice {auc:.3f}")
    with open(out, "w") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
