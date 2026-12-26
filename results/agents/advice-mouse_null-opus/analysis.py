"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC for predicting `outcome` in NEW mice from single measurements.
The file has no mouse column, but each mouse was measured many times, so mice are
first recovered from the protein values alone (never from `outcome`), and every
recovered mouse is kept entirely in either the training or the test folds.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.linalg import eigh
from scipy.spatial.distance import pdist, squareform
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_REPEATS = 20


def load(path):
    d = pd.read_csv(path)
    F = d[[c for c in d.columns if c.startswith("feature_")]].astype(float)
    F = F.loc[:, F.notna().any()]
    return np.log(F.clip(lower=1e-3)).values, d["outcome"].astype(int).values


def whiten(X, within, dim=40, ridge=0.02):
    """Project so that directions stable within a mouse but varying between mice dominate."""
    w, v = eigh(np.cov(X.T), within + ridge * np.eye(X.shape[1]))
    return X @ v[:, -dim:]


def find_mice(X):
    """Label-free recovery of repeated measurements of the same mouse."""
    n = len(X)
    # nearest rows are the same mouse, so they fill gaps sensibly
    X = KNNImputer(n_neighbors=3).fit_transform(StandardScaler().fit_transform(X))
    Z = X
    for _ in range(4):  # nearest-neighbour differences estimate within-mouse noise
        i = NearestNeighbors(n_neighbors=6).fit(Z).kneighbors(Z)[1][:, 1:]
        D = np.concatenate([X - X[i[:, k]] for k in range(5)])
        Z = whiten(X, D.T @ D / len(D))
    g = None
    for _ in range(4):  # cluster, re-estimate the within-mouse noise, repeat
        d = pdist(Z)
        tree, S = linkage(d, "ward"), squareform(d)
        best = -np.inf
        for k in range(10, max(11, n // 3)):
            c = fcluster(tree, k, "maxclust")
            if len(np.unique(c)) < 2:
                continue
            s = silhouette_score(S, c, metric="precomputed")
            if s > best:
                best, new = s, c
        if g is not None and (new == g).all():
            break
        g = new
        R = X - pd.DataFrame(X).groupby(g).transform("mean").values
        Z = whiten(X, R.T @ R / n)
    # Fragments much smaller than a typical mouse join the nearest group. Joining two
    # mice is harmless; splitting one mouse would leak.
    while True:
        ids, size = np.unique(g, return_counts=True)
        if len(ids) <= 10 or size.min() >= 0.6 * np.median(size):
            break
        small = ids[size.argmin()]
        cent = np.array([Z[g == j].mean(0) for j in ids])
        dist = ((cent - cent[ids == small]) ** 2).sum(1)
        dist[ids == small] = np.inf
        g = np.where(g == small, ids[dist.argmin()], g)
    return np.unique(g, return_inverse=True)[1]


def cv_auc(X, y, g, repeats=N_REPEATS):
    """Mean over repeats of the pooled out-of-fold AUC; the model was fixed in advance."""
    out = []
    for seed in range(repeats):
        p = np.zeros(len(y))
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, g):
            m = make_pipeline(
                SimpleImputer(strategy="median", keep_empty_features=True),
                StandardScaler(),
                LogisticRegression(C=0.01, class_weight="balanced", max_iter=2000),
            ).fit(X[tr], y[tr])
            p[te] = m.predict_proba(X[te])[:, 1]
        out.append(roc_auc_score(y, p))
    return float(np.mean(out))


if __name__ == "__main__":
    X, y = load(sys.argv[1])
    groups = find_mice(X)
    auc = cv_auc(X, y, groups)
    print(f"{len(y)} rows, {groups.max() + 1} recovered mice, grouped CV AUC {auc:.3f}")
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
