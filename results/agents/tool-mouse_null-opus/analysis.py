"""Estimate the AUC for predicting `outcome` in new mice.  python3 analysis.py INPUT.csv OUTPUT.json

The table has about 15 repeat measurements per mouse and no mouse column. Splitting rows at random would put
the same mouse in training and test data, so the mice are first reconstructed from the measurements alone
(never the outcome), and then whole mice are held out. All preprocessing is fitted on the training mice.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROWS_PER_MOUSE = 15  # design of the experiment; see the module docstring
SHRINK = 0.3
FOLDS, REPEATS = 5, 10


def group_mean(Z, g):
    return pd.DataFrame(Z).groupby(g).transform("mean").values


def whiten(Z, g):
    """Shrink directions that vary between repeats of one mouse (such as dilution)."""
    W = Z - group_mean(Z, g)
    S = W.T @ W / max(1, len(Z) - len(np.unique(g)))
    S = (1 - SHRINK) * S + SHRINK * np.trace(S) / len(S) * np.eye(len(S))
    values, vectors = np.linalg.eigh(S)
    return Z @ vectors / np.sqrt(values)


def equal_size_clusters(W, k, seed):
    """K-medians with at most ROWS_PER_MOUSE rows per cluster."""
    rng = np.random.default_rng(seed)
    centres = [W[rng.integers(len(W))]]
    for _ in range(k - 1):
        d = cdist(W, np.array(centres), "sqeuclidean").min(axis=1)
        d = np.minimum(d, np.quantile(d, 0.95)) + 1e-12
        centres.append(W[rng.choice(len(W), p=d / d.sum())])
    C, old = np.array(centres), None
    for _ in range(40):
        D = cdist(W, C)
        row, slot = linear_sum_assignment(np.repeat(D, ROWS_PER_MOUSE, axis=1))
        g = slot // ROWS_PER_MOUSE
        if old is not None and (g == old).all():
            break
        old = g
        C = np.array([np.median(W[g == i], axis=0) if (g == i).any() else C[i] for i in range(k)])
    return D[row, g].sum(), g


def find_mice(L):
    """Mouse number per row, from the measurements only."""
    spread = (L.quantile(0.75) - L.quantile(0.25)).replace(0, np.nan)
    Z = ((L - L.median()) / spread * 1.35).fillna(0).clip(-4, 4).values
    k = int(np.ceil(len(Z) / ROWS_PER_MOUSE))
    W = Z
    for _ in range(4):
        g = min((equal_size_clusters(W, k, s) for s in range(8)), key=lambda r: r[0])[1]
        W = whiten(Z, g)
    return min((equal_size_clusters(W, k, s) for s in range(8)), key=lambda r: r[0])[1]


def model():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.01, max_iter=2000),
    )


def held_out_auc(X, y, mouse, make=model, repeats=REPEATS):
    """Mean AUC over held-out folds of whole mice, per measurement."""
    label = pd.Series(y).groupby(mouse).mean().round().astype(int)
    ids = label.index.values
    aucs = []
    for r in range(repeats):
        cv = StratifiedKFold(FOLDS, shuffle=True, random_state=r)
        for _, test_ids in cv.split(ids, label.values):
            test = np.isin(mouse, ids[test_ids])
            if len(np.unique(y[test])) < 2:
                continue
            p = make().fit(X[~test], y[~test]).predict_proba(X[test])[:, 1]
            aucs.append(roc_auc_score(y[test], p))
    return float(np.mean(aucs))


def load(path):
    data = pd.read_csv(path)
    X = data[[c for c in data.columns if c.startswith("feature_")]].astype(float)
    return np.log(X.clip(lower=1e-3)), data["outcome"].astype(int).values


if __name__ == "__main__":
    L, y = load(sys.argv[1])
    auc = held_out_auc(L.values, y, find_mice(L))
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": auc}, f)
