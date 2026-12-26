"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC for predicting `outcome` in people not seen in training.

The file has several recordings per person but no person identifier, so:
 1. recover the persons from the features alone (the outcome is never used):
    find mutually-nearest sets of recordings, learn from them which features are
    stable within a person, repeat, then partition all rows into persons;
 2. run repeated 5-fold cross-validation with each person kept in one fold, using
    one fixed ensemble (no model selection, so no selection optimism).
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.spatial.distance import cdist
from scipy.stats import norm, rankdata
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
REPEATS = 5


def normal_scores(X):
    """Rank-based normal scores per feature (unsupervised)."""
    Z = norm.ppf((np.apply_along_axis(rankdata, 0, X) - .5) / len(X))
    Z = Z[:, Z.std(0) > 1e-9]
    return (Z - Z.mean(0)) / Z.std(0)


def cosine_distance(P):
    D = cdist(P, P, "cosine")
    D = np.maximum((D + D.T) / 2, 0)
    np.fill_diagonal(D, 0)
    return D


def pca(Z):
    return PCA(min(150, len(Z) - 1, Z.shape[1]), svd_solver="full").fit_transform(Z)


def group_size(D):
    """Recordings per person: the largest k for which closed sets cover at least 10% of rows.

    Too small a k would split people across folds and inflate the AUC; too large is harmless.
    """
    ks = [k for k in range(2, 9) if k * len(closed_sets(D, k)) >= .1 * len(D)]
    return max(ks, default=2)


def closed_sets(D, k):
    """Sets of k rows that are all each other's k-1 nearest neighbours."""
    o = np.argsort(D + 9 * np.eye(len(D)), 1)[:, :k - 1]
    T = [frozenset([i, *o[i]]) for i in range(len(D))]
    return [sorted(T[i]) for i in range(len(D)) if i == min(T[i]) and all(T[j] == T[i] for j in T[i])]


def within_whiten(P, sets, shrink=.3):
    R = np.vstack([P[s] - P[s].mean(0) for s in sets])
    W = R.T @ R / sum(len(s) - 1 for s in sets)
    W = (1 - shrink) * W + shrink * np.eye(len(W)) * np.trace(W) / len(W)
    w, V = np.linalg.eigh(W)
    return P @ V / np.sqrt(w)


def capped_linkage(D, cap):
    """Average-linkage clustering with a maximum cluster size."""
    n = len(D)
    D = D.copy()
    np.fill_diagonal(D, np.inf)
    size, g = np.ones(n), np.arange(n)
    while True:
        i, j = np.unravel_index(np.argmin(D), D.shape)
        if not np.isfinite(D[i, j]):
            return np.unique(g, return_inverse=True)[1]
        if size[i] + size[j] > cap:
            D[i, j] = D[j, i] = np.inf
            continue
        new = (size[i] * D[i] + size[j] * D[j]) / (size[i] + size[j])
        new[size + size[i] + size[j] > cap] = np.inf
        new[i] = new[j] = np.inf
        D[i] = D[:, i] = new
        D[j] = D[:, j] = np.inf
        size[i] += size[j]
        g[g == j] = i


def swap_refine(D, g, k):
    """Pool incomplete groups into groups of k, then swap rows while it tightens the groups."""
    n = len(D)
    full = np.where(np.bincount(g) == k)[0]
    new = -np.ones(n, int)
    for a, q in enumerate(full):
        new[g == q] = a
    rest = np.where(new == -1)[0]
    rest = rest[np.argsort(g[rest], kind="stable")]
    new[rest] = len(full) + np.arange(len(rest)) // k
    g = new
    for _ in range(3 * n):
        M = np.zeros((n, g.max() + 1))
        M[np.arange(n), g] = 1
        C = D @ M
        own = C[np.arange(n), g]
        A = C[:, g] - D
        delta = A + A.T - own[:, None] - own[None]
        delta[g[:, None] == g[None]] = 0
        i, j = np.unravel_index(np.argmin(delta), delta.shape)
        if delta[i, j] > -1e-9:
            break
        g[i], g[j] = g[j], g[i]
    return g


def find_persons(X):
    Z = normal_scores(X)
    D = cosine_distance(pca(Z))
    k = group_size(D)
    sets = closed_sets(D, k)
    for _ in range(8):
        if len(sets) < 20:
            break
        within = np.mean([Z[s].var(0, ddof=1) for s in sets], 0)
        icc = np.clip(1 - within / Z.var(0), .01, 1)
        D = cosine_distance(within_whiten(pca(Z * icc ** 2), sets))
        sets = closed_sets(D, k)
    return swap_refine(D, capped_linkage(D, k), k)


def fit_predict(Xtr, ytr, Xte):
    svm = make_pipeline(StandardScaler(), SVC(C=2)).fit(Xtr, ytr)
    et = ExtraTreesClassifier(200, min_samples_leaf=2, max_features=.1, n_jobs=4, random_state=0).fit(Xtr, ytr)
    gb = LGBMClassifier(n_estimators=100, learning_rate=.05, num_leaves=8, colsample_bytree=.1, subsample=.7,
                        subsample_freq=1, reg_lambda=5, n_jobs=4, verbose=-1, random_state=0).fit(Xtr, ytr)
    scores = [svm.decision_function(Xte), et.predict_proba(Xte)[:, 1], gb.predict_proba(Xte)[:, 1]]
    return np.mean([rankdata(s) / len(s) for s in scores], 0)


def cross_validate(X, y, groups, repeats=REPEATS):
    """Out-of-fold scores, one row per repeat."""
    P = np.zeros((repeats, len(y)))
    for r in range(repeats):
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=r).split(X, y, groups):
            P[r, te] = fit_predict(X[tr], y[tr], X[te])
    return P


def load(path):
    d = pd.read_csv(path)
    X = d[[c for c in d.columns if c.startswith("feature_")]].astype(float)
    X = X.replace([np.inf, -np.inf], np.nan)
    return X.fillna(X.median()).fillna(0).values, d["outcome"].astype(int).values


def main(src, dst):
    X, y = load(src)
    persons = find_persons(X)
    P = cross_validate(normal_scores(X), y, persons)
    auc = float(np.mean([roc_auc_score(y, p) for p in P]))
    with open(dst, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
    print(f"rows {len(y)}, persons {persons.max() + 1}, AUC {auc:.4f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
