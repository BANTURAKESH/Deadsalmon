"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Rows are replicate measurements (15 per mouse) but the file has no mouse id. Ordinary row-wise
CV puts replicates of one mouse in both train and test and measures mouse recognition, not
prediction for new mice. So: (1) recover mice from features/missingness only (never `outcome`),
(2) cross-validate with whole mice held out, tuning inside the training mice only.
"""
import json
import sys
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

REPLICATES = 15
CS = [1e-4, 1e-3, 1e-2, 1e-1]


def features(df):
    X = df[[c for c in df.columns if c.startswith("feature_")]].astype(float)
    return X if X.min().min() <= 0 else np.log(X)


def whiten(X, rows, g, shrink=0.1):
    """Scale space so that within-mouse (dilution/technical) variation is spherical."""
    V = X[rows]
    lab = np.unique(g, return_inverse=True)[1]
    R = V - pd.DataFrame(V).groupby(lab).transform("mean").values
    S = R.T @ R / max(len(R) - lab.max() - 1, 1)
    S = (1 - shrink) * S + shrink * np.trace(S) / len(S) * np.eye(len(S))
    w, U = np.linalg.eigh(S)
    return X @ U / np.sqrt(w)


def recover_mice(F):
    n, k = len(F), max(int(round(len(F) / REPLICATES)), 2)
    F = F.T.drop_duplicates().T
    miss = F.isna()
    gappy = (miss.mean() > 0.03).values  # proteins missing for whole mice
    pat = np.unique(miss.values[:, gappy], axis=0, return_inverse=True)[1].ravel()
    X = F.loc[:, ~gappy]
    X = StandardScaler().fit_transform(X.fillna(X.median()))
    X = X[:, X.std(0) > 0]
    # Seed the within-mouse covariance with missingness patterns that contain exactly one mouse
    seed = np.bincount(pat)[pat] == REPLICATES
    if seed.sum() >= 5 * REPLICATES:
        Z = whiten(X, seed, pat[seed])
    else:  # fallback: start from plain clusters
        Z = whiten(X, np.ones(n, bool), fcluster(linkage(X, "ward"), k, "maxclust"))
    for _ in range(3):
        g = fcluster(linkage(Z, "ward"), k, "maxclust")
        Z = whiten(X, np.ones(n, bool), g)
    # Absorb fragments into the nearest group: a merged group is safe for CV, a split mouse leaks
    while True:
        ids, size = np.unique(g, return_counts=True)
        if size.min() >= REPLICATES * 0.8 or len(ids) <= 10:
            return g
        s = ids[size.argmin()]
        cen = dict((i, Z[g == i].mean(0)) for i in ids)
        others = [i for i in ids if i != s]
        g[g == s] = min(others, key=lambda i: np.sum((cen[i] - cen[s]) ** 2))


def model(C):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=C, max_iter=500))


def splits(y, g, k, seed):
    cv = StratifiedGroupKFold(k, shuffle=True, random_state=seed)
    for a, b in cv.split(y, y, g):
        if len(set(y[a])) == 2 and len(set(y[b])) == 2:
            yield a, b


def fold_auc(X, y, a, b, C):
    return roc_auc_score(y[b], model(C).fit(X[a], y[a]).decision_function(X[b]))


def nested_auc(X, y, g, repeats=6):
    out = []
    for r in range(repeats):
        for a, b in splits(y, g, 5, r):
            inner = list(splits(y[a], g[a], 4, r))
            sc = [np.mean([fold_auc(X[a], y[a], i, j, C) for i, j in inner]) if inner else 0
                  for C in CS]
            out.append(fold_auc(X, y, a, b, CS[int(np.argmax(sc))]))
    return float(np.mean(out)), out


def main(inp, outp):
    df = pd.read_csv(inp)
    y, F = df["outcome"].astype(int).values, features(df)
    g = recover_mice(F)
    auc, folds = nested_auc(F.values, y, g)
    sizes = np.unique(g, return_counts=True)[1].tolist()
    print("groups", len(sizes), "sizes", dict(Counter(sizes)))
    print("grouped AUC %.3f (fold sd %.3f)" % (auc, np.std(folds)))
    with open(outp, "w") as f:
        json.dump(dict(auc=auc), f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
