"""Estimate the AUC for predicting `outcome` in new people.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The rows are samples, not people: samples come in closely matching pairs that
share an outcome, i.e. most people were sampled twice, and the file has no
person ID. Random cross-validation would put one sample of a person in training
and the other in test, and score recognition of the person. So we first infer
which samples belong together (from the features only, never the outcome) and
then keep each inferred person entirely within one fold.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_REPEATS = 20
N_FOLDS = 5


def pair_up(sim):
    """Pair all samples to maximise total similarity: greedy, then swaps."""
    n = len(sim)
    i, j = np.triu_indices(n, 1)
    free = np.ones(n, bool)
    pairs = []
    for k in np.argsort(-sim[i, j], kind="stable"):
        if free[i[k]] and free[j[k]]:
            free[i[k]] = free[j[k]] = False
            pairs.append([i[k], j[k]])
    improved = True
    while improved:
        improved = False
        for p in range(len(pairs)):
            for q in range(p):
                (a, b), (c, d) = pairs[p], pairs[q]
                now = sim[a, b] + sim[c, d]
                x, z = sim[a, c] + sim[b, d], sim[a, d] + sim[b, c]
                if max(x, z) > now + 1e-12:
                    pairs[p], pairs[q] = ([a, c], [b, d]) if x >= z else ([a, d], [b, c])
                    improved = True
    return pairs


def infer_people(X):
    """Group samples by person, using the features only."""
    n = len(X)
    R = np.apply_along_axis(rankdata, 0, X)
    R = (R - R.mean(0)) / (R.std(0) + 1e-9)
    U, s, _ = np.linalg.svd(R, full_matrices=False)
    # The leading components are shared sample-quality effects, not identity.
    links = pair_up(np.corrcoef(U[:, 2:] * np.sqrt(s[2:])))
    # Also join any larger sets of strongly similar samples (3+ per person).
    # Pairing unrelated leftovers is harmless: it only constrains the folds.
    D = 1 - np.corrcoef(U[:, 4:] * s[4:])
    np.fill_diagonal(D, 0)
    c = fcluster(linkage(squareform(D, checks=False), "average"), 0.7, "distance")
    for k in np.unique(c):
        m = np.flatnonzero(c == k)
        links += [[m[0], o] for o in m[1:]]
    a, b = np.array(links).T
    return connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)))[1]


def grouped_auc(X, y, groups):
    aucs = []
    for r in range(N_REPEATS):
        cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=r)
        pred = np.zeros(len(y))
        for tr, te in cv.split(X, y, groups):
            model = make_pipeline(StandardScaler(), LogisticRegression(C=1e-3, max_iter=1000))
            pred[te] = model.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, pred))
    return float(np.mean(aucs))


def main(src, dst):
    df = pd.read_csv(src)
    y = df["outcome"].to_numpy().astype(int)
    X = df[[c for c in df.columns if c.startswith("feature_")]].fillna(0).to_numpy(float)
    auc = grouped_auc(X, y, infer_people(X))
    with open(dst, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
