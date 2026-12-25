#!/usr/bin/env python3
"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC for predicting `outcome` from gene expression in NEW patients.

The file has no patient column, but samples can be repeat visits by one patient.
Repeats are recovered from sample-sample correlation, and whole patients are held
out in cross-validation. All scaling and gene selection happens inside the
training folds. The model is fixed in advance: the mean of a ridge logistic
regression on all genes and one on the top 50 genes.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

REPEATS, FOLDS, TOP_K = 20, 5, 50


def infer_patients(X, y):
    """Cluster samples whose correlation stands clear of the unrelated-pair bulk."""
    Z = X.astype(float).copy()
    for c in np.unique(y):  # class shift must not make unrelated patients look alike
        Z[y == c] -= Z[y == c].mean(0)
    Z /= Z.std(0) + 1e-9
    C = np.corrcoef(Z)
    r = np.sort(C[np.triu_indices(len(C), 1)])
    med = np.median(r)
    # lower half only, so that repeat pairs do not inflate the spread
    sd = (med - np.quantile(r, 0.1587)) + 1e-9
    floor = med + 5 * sd
    tail = np.r_[floor, r[r > floor]]
    cut = floor
    if len(tail) > 1:  # put the cut in the widest gap above the bulk
        i = int(np.argmax(np.diff(tail)))
        if tail[i + 1] - tail[i] > 2 * sd:
            cut = (tail[i] + tail[i + 1]) / 2
    D = np.clip(1 - C, 0, None)
    np.fill_diagonal(D, 0)
    D = (D + D.T) / 2
    tree = linkage(squareform(D, checks=False), "average")
    return fcluster(tree, 1 - cut, "distance") - 1


def patient_level(X, y, g):
    """One averaged row per patient (per outcome, should a patient have both)."""
    keys, inv = np.unique(np.c_[g, y], axis=0, return_inverse=True)
    inv = np.ravel(inv)
    M = np.zeros((len(keys), X.shape[1]))
    np.add.at(M, inv, X)
    return M / np.bincount(inv)[:, None], keys[:, 1]


def fit_predict(Xtr, ytr, gtr, Xte):
    P, py = patient_level(Xtr, ytr, gtr)
    mu, sd = P.mean(0), P.std(0) + 1e-9
    P, T = (P - mu) / sd, (Xte - mu) / sd
    a, b = P[py == 1], P[py == 0]
    se = np.sqrt(a.var(0) / len(a) + b.var(0) / len(b) + 1e-9)
    top = np.argsort(-np.abs(a.mean(0) - b.mean(0)) / se)[:TOP_K]
    score = np.zeros(len(T))
    for cols in (np.arange(P.shape[1]), top):
        m = LogisticRegression(C=1.0 / len(cols), class_weight="balanced", max_iter=500)
        m.fit(P[:, cols], py)
        spread = m.decision_function(P[:, cols]).std() + 1e-9
        score += m.decision_function(T[:, cols]) / spread
    return score


def cv_auc(X, y, g, repeats=REPEATS):
    """Mean held-out-fold AUC over repeated CV that keeps patients intact."""
    ids = np.unique(g)
    py = np.array([int(y[g == i].mean() >= 0.5) for i in ids])
    k = max(2, min(FOLDS, np.bincount(py, minlength=2).min()))
    aucs = []
    for rep in range(repeats):
        for _, te in StratifiedKFold(k, shuffle=True, random_state=rep).split(ids, py):
            m = np.isin(g, ids[te])
            if len(np.unique(y[m])) < 2 or len(np.unique(y[~m])) < 2:
                continue
            aucs.append(roc_auc_score(y[m], fit_predict(X[~m], y[~m], g[~m], X[m])))
    return float(np.mean(aucs))


def load(path):
    d = pd.read_csv(path)
    d = d[d["outcome"].notna()]
    X = d[[c for c in d.columns if c.startswith("gene_")]].astype(float)
    X = X.fillna(X.median()).fillna(0).to_numpy()
    return X, d["outcome"].astype(int).to_numpy()


def main(src, dst):
    X, y = load(src)
    g = infer_patients(X, y)
    auc = cv_auc(X, y, g)
    print(f"{len(y)} samples, {g.max() + 1} inferred patients, AUC {auc:.3f}")
    with open(dst, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
