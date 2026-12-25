"""Estimate the AUC for predicting `outcome` from gene expression in NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Rows are samples, not patients: some patients gave several samples, and the file
has no patient ID. Randomly splitting rows would put the same person in train and
test. So we
  1. recover patient groups from expression alone (outcome is never used),
  2. keep each group on one side of every split (outer and inner),
  3. do all scaling, gene selection and model selection inside the training folds.
"""
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

# (nuisance PCs removed, model, size): "top" = signed t-weighted sum of the k best
# genes; "ridge" = kernel ridge on all genes with penalty = size * mean eigenvalue.
CANDIDATES = [(pc, m, s) for pc in (0, 10)
              for m, s in (("top", 5), ("top", 20), ("top", 100), ("ridge", 1.0), ("ridge", 10.0))]


def find_patients(X, n_pc=10, n_sd=4.0):
    """Group samples whose residual profiles are far more alike than the bulk of pairs."""
    n = len(X)
    Z = X - X.mean(0)
    sd = Z.std(0)
    Z = Z[:, sd > 0] / sd[sd > 0]
    # Leading components are shared variation (batch, cell mix) that hides identity.
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    k = min(n_pc, n // 10)
    C = np.corrcoef(Z - (U[:, :k] * S[:k]) @ Vt[:k])
    pairs = C[np.triu_indices(n, 1)]
    med = np.median(pairs)
    mad = 1.4826 * np.median(np.abs(pairs - med))
    while True:
        A = C > med + n_sd * mad
        np.fill_diagonal(A, False)
        groups = connected_components(A, directed=False)[1]
        # A huge component means chaining, not a person: tighten the threshold.
        if np.bincount(groups).max() <= max(10, 0.1 * n):
            return groups
        n_sd += 0.25


def score_candidates(Xtr, ytr, gtr, Xte, candidates):
    """Fit candidates on training patients; return {candidate: test scores}."""
    # One averaged profile per training patient, so repeats are not counted twice.
    key = np.unique(gtr * 2 + ytr, return_inverse=True)[1].ravel()
    cnt = np.bincount(key)
    M = np.zeros((len(cnt), len(ytr)))
    M[key, np.arange(len(ytr))] = 1.0 / cnt[key]
    P, y = M @ Xtr, np.round(M @ ytr).astype(int)
    mu, sd = P.mean(0), P.std(0)
    sd[sd == 0] = 1
    P, T = (P - mu) / sd, (Xte - mu) / sd
    out = {}
    for pc in sorted({c[0] for c in candidates}):
        A, B = P, T
        if pc:
            w, U = np.linalg.eigh(P @ P.T)
            k = min(pc, len(P) // 5)
            V = P.T @ (U[:, -k:] / np.sqrt(np.maximum(w[-k:], 1e-9)))
            A, B = P - (P @ V) @ V.T, T - (T @ V) @ V.T
        a, b = A[y == 1], A[y == 0]
        pooled = (((a - a.mean(0)) ** 2).sum(0) + ((b - b.mean(0)) ** 2).sum(0)) / (len(y) - 2)
        t = (a.mean(0) - b.mean(0)) / np.sqrt(pooled * (1 / len(a) + 1 / len(b)) + 1e-9)
        order = np.argsort(-np.abs(t))
        K = None
        for c in candidates:
            if c[0] != pc:
                continue
            if c[1] == "top":
                g = order[:c[2]]
                out[c] = B[:, g] @ t[g]
            else:
                if K is None:
                    K, Kt = A @ A.T, B @ A.T
                lam = c[2] * np.trace(K) / len(K)
                out[c] = Kt @ np.linalg.solve(K + lam * np.eye(len(K)), y - y.mean())
    return out


def splits(y, g, n_splits, seed):
    for tr, te in StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(y, y, g):
        if len(np.unique(y[te])) == 2 and len(np.unique(y[tr])) == 2:
            yield tr, te


def nested_auc(X, y, g, repeats=10, n_outer=5, n_inner=4):
    """Mean held-out-patient AUC of the whole procedure, model selection included."""
    aucs = []
    for r in range(repeats):
        for f, (tr, te) in enumerate(splits(y, g, n_outer, r)):
            inner = {c: [] for c in CANDIDATES}
            for a, b in splits(y[tr], g[tr], n_inner, 1000 + 10 * r + f):
                a, b = tr[a], tr[b]
                for c, s in score_candidates(X[a], y[a], g[a], X[b], CANDIDATES).items():
                    inner[c].append(roc_auc_score(y[b], s))
            best = max(CANDIDATES, key=lambda c: np.mean(inner[c]) if inner[c] else 0)
            s = score_candidates(X[tr], y[tr], g[tr], X[te], [best])[best]
            aucs.append(roc_auc_score(y[te], s))
    return float(np.mean(aucs))


def load(path):
    d = pd.read_csv(path)
    X = d[[c for c in d.columns if c.startswith("gene_")]].astype(float)
    X = X.fillna(X.median()).fillna(0.0).to_numpy()
    return X, d["outcome"].to_numpy().astype(int)


def main():
    X, y = load(sys.argv[1])
    g = find_patients(X)
    auc = nested_auc(X, y, g)
    print(f"{len(y)} samples, {g.max() + 1} inferred patients, AUC {auc:.3f}")
    with open(sys.argv[2], "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    main()
