"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC of a gene-expression classifier for `outcome` on new patients.

Processing batches shift expression and can differ in progression rate, so a naive
cross-validated AUC can reward recognising the batch. This script
  1. finds batches from expression alone (never from outcome): clusters in the
     principal components that exceed a permuted-data noise level;
  2. cross-validates, stratified by batch x outcome, with batch centring, scaling, gene
     selection and model fitting all learned on the training folds only;
  3. scores only pairs of patients from the same batch, so batch cannot contribute.
With no batch structure this reduces to ordinary repeated cross-validation.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import StratifiedKFold

SEED, FOLDS, REPEATS, TOP = 0, 5, 10, 20


def load(path):
    d = pd.read_csv(path)
    d = d[d.outcome.notna()]
    X = d[[c for c in d.columns if c.startswith("gene_")]].to_numpy(float)
    med = np.nan_to_num(np.nanmedian(X, axis=0))
    return np.where(np.isnan(X), med, X), d.outcome.to_numpy(int)


def find_batches(X):
    rng = np.random.default_rng(SEED)
    Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
    u, s, _ = np.linalg.svd(Z, full_matrices=False)
    noise = max(np.linalg.svd(rng.permuted(Z, axis=0), compute_uv=False)[0]
                for _ in range(5))
    k = min(int((s > 1.05 * noise).sum()), 10)
    one = np.zeros(len(X), int)
    if k == 0:
        return one
    P = u[:, :k] * s[:k]
    best, labels = 0.5, one  # require clearly separated clusters
    for c in range(2, k + 4):
        lab = KMeans(c, n_init=20, random_state=SEED).fit_predict(P)
        if np.bincount(lab).min() < 8:
            continue
        sil = silhouette_score(P, lab)
        if sil > best:
            best, labels = sil, lab
    return labels


def within_batch_auc(y, score, b):
    num = den = 0.0
    for g in np.unique(b):
        m = b == g
        n1 = y[m].sum()
        n0 = m.sum() - n1
        if n1 and n0:
            num += rankdata(score[m])[y[m] == 1].sum() - n1 * (n1 + 1) / 2
            den += n1 * n0
    return num / den


def fit_predict(Xa, ya, ba, Xb, bb):
    """Sum of a dense ridge score and a sparse top-gene ridge score (fixed in advance)."""
    Xa, Xb, t = Xa.copy(), Xb.copy(), ya.astype(float)
    for g in np.unique(ba):
        m = ba == g
        mu = Xa[m].mean(0)
        Xa[m] -= mu
        Xb[bb == g] -= mu
        t[m] -= t[m].mean()
    sd = Xa.std(0) + 1e-9
    Xa, Xb = Xa / sd, Xb / sd
    K = Xa @ Xa.T
    w_dense = Xa.T @ np.linalg.solve(K + np.trace(K) / len(K) * np.eye(len(K)), t)
    top = np.argsort(-np.abs(Xa.T @ t))[:TOP]
    A = Xa[:, top]
    w_top = np.linalg.solve(A.T @ A + 0.5 * len(t) * np.eye(A.shape[1]), A.T @ t)
    # unit-norm weights put both scores on the same scale
    return (Xb @ w_dense / (np.linalg.norm(w_dense) + 1e-12)
            + Xb[:, top] @ w_top / (np.linalg.norm(w_top) + 1e-12))


def cv_auc(X, y, b, repeats=REPEATS, seed=SEED):
    strata = b * 2 + y
    n = np.bincount(strata)
    # pool strata too small to be split over the folds
    strata = np.where(n[strata] < FOLDS, 10_000 + y, strata)
    aucs = []
    for r in range(repeats):
        score = np.zeros(len(y))
        cv = StratifiedKFold(FOLDS, shuffle=True, random_state=seed + r)
        for a, c in cv.split(X, strata):
            score[c] = fit_predict(X[a], y[a], b[a], X[c], b[c])
        aucs.append(within_batch_auc(y, score, b))
    return float(np.mean(aucs))


def main():
    X, y = load(sys.argv[1])
    b = find_batches(X)
    auc = cv_auc(X, y, b)
    print("batches (n, progression rate):",
          [(int((b == g).sum()), round(float(y[b == g].mean()), 2)) for g in np.unique(b)])
    print("within-batch cross-validated AUC: %.3f" % auc)
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main()
