"""Predict `outcome` from gene expression and estimate the AUC on NEW PATIENTS.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Rows are cells, several per patient, and no column names the patient. Cells of one patient in both
training and test data inflate the AUC, so patients are estimated from the expression values alone
(the outcome is never used for this) and each estimated patient is kept in one fold.

  1. Estimate cell types, then alternate between "cell type" and "patient" effects.
  2. Choose plausible numbers of patients: groups found on one half of the genes must predict the
     other half. Keep every number scoring close to the best.
  3. Grouped cross-validation of an L2 logistic regression, averaged over those groupings.

The estimated patients are not exact, so the AUC is probably still optimistic.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

SEED = 0


def pcs(A, k):
    u, s, _ = np.linalg.svd(A - A.mean(0), full_matrices=False)
    return u[:, :k] * s[:k]


def n_cell_types(X):
    P = pcs(X, 10)
    score = {k: silhouette_score(P, KMeans(k, n_init=10, random_state=SEED).fit_predict(P))
             for k in range(2, min(11, len(X) - 1))}
    return max(score, key=score.get)


def group(A, types0, K, M, iters=8):
    """Split rows into cell type (K) and patient (M) effects."""
    T = types0.copy()
    patient_effect = np.zeros_like(A)
    for _ in range(iters):
        rest = A - patient_effect
        type_mean = np.array([rest[T == k].mean(0) if (T == k).any() else rest.mean(0)
                              for k in range(K)])
        R = A - type_mean[T]
        g = AgglomerativeClustering(M, linkage="ward").fit_predict(pcs(R, 30))
        patient_mean = np.array([R[g == k].mean(0) for k in range(M)])
        patient_effect = patient_mean[g]
        B = A - patient_effect
        T = ((B ** 2).sum(1)[:, None] - 2 * B @ type_mean.T + (type_mean ** 2).sum(1)).argmin(1)
    return g, T


def heldout_score(X, K, candidates):
    """Share of the other half's within-type variance explained by the other cells of a group."""
    order = np.random.RandomState(SEED).permutation(X.shape[1])
    half = X.shape[1] // 2
    score = dict.fromkeys(candidates, 0.0)
    for a, b in [(order[:half], order[half:]), (order[half:], order[:half])]:
        A, B = X[:, a], X[:, b]
        types0 = KMeans(K, n_init=10, random_state=SEED).fit_predict(pcs(A, K))
        for M in candidates:
            g, T = group(A, types0, K, M)
            means = np.array([B[T == k].mean(0) if (T == k).any() else B.mean(0) for k in range(K)])
            R = B - means[T]
            n = np.bincount(g, minlength=M)[g][:, None]
            sums = np.array([R[g == k].sum(0) for k in range(M)])[g]
            pred = np.where(n > 1, (sums - R) / np.maximum(n - 1, 1), 0)
            w = np.clip((R * pred).sum() / max((pred ** 2).sum(), 1e-12), 0, 1)
            score[M] += (1 - ((R - w * pred) ** 2).sum() / (R ** 2).sum()) / 2
    return score


def cv_auc(X, y, groups, repeats):
    aucs = []
    for r in range(repeats):
        if groups is None:
            splits = StratifiedKFold(5, shuffle=True, random_state=r).split(X, y)
        else:
            splits = StratifiedGroupKFold(5, shuffle=True, random_state=r).split(X, y, groups)
        out = np.zeros(len(y))
        for train, test in splits:
            if len(np.unique(y[train])) < 2:
                out[test] = 0.0
                continue
            model = LogisticRegression(C=0.003, max_iter=2000).fit(X[train], y[train])
            out[test] = model.predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y, out))
    return float(np.mean(aucs))


def main(inp, outp):
    data = pd.read_csv(inp)
    X = data[[c for c in data.columns if c.startswith("gene_")]].to_numpy(float)
    y = data["outcome"].to_numpy(int)
    n = len(y)

    K = n_cell_types(X)
    candidates = sorted({int(np.clip(round(n / s), 6, n - 1))
                         for s in (40, 27, 20, 16, 13, 11.5, 10, 9, 8, 6.5, 5)})
    score = heldout_score(X, K, candidates)
    best = max(score.values())

    if best < 0.01:  # no sign of repeated individuals
        chosen = []
        auc = cv_auc(X, y, None, 5)
    else:
        chosen = [M for M in candidates if score[M] >= 0.93 * best]
        types0 = KMeans(K, n_init=10, random_state=SEED).fit_predict(pcs(X, K))
        auc = float(np.mean([cv_auc(X, y, group(X, types0, K, M)[0], 5) for M in chosen]))

    print(f"cell types={K}, patient counts used={chosen}, AUC={auc:.3f}")
    with open(outp, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
