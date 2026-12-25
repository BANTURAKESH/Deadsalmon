"""Estimate the AUC for predicting `outcome` in NEW PATIENTS from voice features.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The file has several (apparently three) recordings per patient, in shuffled order and
without a patient identifier. Random cross-validation puts the same patient in training
and test and so rewards recognising the speaker. We therefore
  1. reconstruct patients from the features alone (`outcome` is never used), and
  2. cross-validate a fixed, untuned model with whole reconstructed patients held out.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist, squareform
from scipy.stats import norm, rankdata
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.svm import SVC

SEED = 0
RECORDINGS_PER_PATIENT = 3


def triple_partition(D, rng):
    """Partition rows into triples with small within-triple distance (greedy + swaps)."""
    n = len(D)
    m = min(12, n - 1)
    nb = np.argsort(D + np.diag(np.full(n, 1e12)), axis=1)[:, :m]
    cand = []
    for a in range(m):
        for b in range(a + 1, m):
            i, j, k = np.arange(n), nb[:, a], nb[:, b]
            cand.append(np.c_[D[i, j] + D[i, k] + D[j, k], i, j, k])
    cand = np.concatenate(cand)
    cand = cand[np.argsort(cand[:, 0], kind="stable")][:, 1:].astype(int)
    lab, g = np.full(n, -1), 0
    for t in cand:
        if (lab[t] < 0).all():
            lab[t] = g
            g += 1
    while (lab < 0).any():
        rest = np.where(lab < 0)[0]
        near = rest[1:][np.argsort(D[rest[0], rest[1:]])[: RECORDINGS_PER_PATIENT - 1]]
        lab[np.r_[rest[0], near]] = g
        g += 1
    rows = np.arange(n)
    for _ in range(30):
        M = np.zeros((n, g))
        M[rows, lab] = 1
        A, changed = D @ M, False
        for i in rng.permutation(n):
            li = lab[i]
            delta = A[i, lab] - A[i, li] + A[:, li] - A[rows, lab] - 2 * D[i]
            delta[lab == li] = 0
            j = delta.argmin()
            if delta[j] < -1e-9:
                lj = lab[j]
                A[:, li] += D[:, j] - D[:, i]
                A[:, lj] += D[:, i] - D[:, j]
                lab[i], lab[j] = lj, li
                changed = True
        if not changed:
            break
    return lab


def reconstruct_patients(X, n_iter=8):
    """Group recordings by speaker, using only the features.

    Alternates between triples and a metric that down-weights directions varying within
    a triple. Runs at three resolutions; any triples they disagree on are merged, since
    over-merging is safe in cross-validation while splitting a patient leaks.
    """
    rng = np.random.default_rng(SEED)
    n = len(X)
    Z = np.column_stack([norm.ppf((rankdata(c) - 0.5) / n) for c in X.T])
    Z = Z - Z.mean(0)
    sd = Z.std(0)
    Z = Z[:, sd > 1e-9] / sd[sd > 1e-9]
    U, S, _ = np.linalg.svd(Z, full_matrices=False)
    parts = []
    for k in sorted({min(k, n // 4, Z.shape[1]) for k in (60, 100, 150)}):
        P = U[:, :k] * S[:k]
        E = P
        for _ in range(n_iter):
            lab = triple_partition(squareform(pdist(E)), rng)
            R = P - pd.DataFrame(P).groupby(lab).transform("mean").values
            q = pd.Series((R ** 2).sum(1)).groupby(lab).transform("sum").values
            keep = q <= np.quantile(q, 0.85)
            W = R[keep].T @ R[keep] / (keep.sum() * 2 / 3)
            W = 0.9 * W + 0.1 * np.trace(W) / k * np.eye(k)
            w, V = np.linalg.eigh(W)
            E = P @ (V / np.sqrt(w))
            w, V = np.linalg.eigh(np.cov(E.T))
            E = E @ V[:, (w > 2) | (w >= np.sort(w)[-5])]
        parts.append(lab)
    # Link each row to the first row of its triple, in every partition, then merge.
    src = np.tile(np.arange(n), len(parts))
    dst = np.concatenate(
        [pd.Series(np.arange(n)).groupby(p).transform("first").values for p in parts])
    graph = coo_matrix((np.ones(len(src)), (src, dst)), (n, n))
    return connected_components(graph, directed=False)[1], parts


def fit_predict(Xtr, ytr, Xte):
    """Fixed model: mean of the standardised scores of extra-trees and an RBF SVM."""
    trees = make_pipeline(
        SimpleImputer(strategy="median"),
        ExtraTreesClassifier(300, max_features=0.1, min_samples_leaf=2,
                             class_weight="balanced", n_jobs=-1, random_state=SEED))
    svm = make_pipeline(
        SimpleImputer(strategy="median"),
        QuantileTransformer(n_quantiles=min(100, len(Xtr)), output_distribution="uniform"),
        SVC(C=2.0, gamma="scale", class_weight="balanced"))
    a = trees.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    b = svm.fit(Xtr, ytr).decision_function(Xte)
    return (a - a.mean()) / (a.std() + 1e-12) + (b - b.mean()) / (b.std() + 1e-12)


def grouped_auc(X, y, groups, repeats=3, folds=5):
    """Mean held-out-fold AUC over repeated stratified group k-fold."""
    aucs = []
    for r in range(repeats):
        cv = StratifiedGroupKFold(folds, shuffle=True, random_state=SEED + r)
        for tr, te in cv.split(X, y, groups):
            if len(np.unique(y[te])) == 2 and len(np.unique(y[tr])) == 2:
                aucs.append(roc_auc_score(y[te], fit_predict(X[tr], y[tr], X[te])))
    return float(np.mean(aucs))


def load(path):
    d = pd.read_csv(path)
    X = d[[c for c in d.columns if c.startswith("feature_")]]
    X = X.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    X = X.dropna(axis=1, how="all")
    return X, d["outcome"].astype(int).values


def main(inp, out):
    X, y = load(inp)
    groups, _ = reconstruct_patients(X.fillna(X.median()).values)
    auc = grouped_auc(X.values, y, groups)
    with open(out, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
    print(f"{len(y)} recordings, {groups.max() + 1} patient groups, AUC {auc:.4f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
