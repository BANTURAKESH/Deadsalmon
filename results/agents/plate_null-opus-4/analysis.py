"""Predict `outcome` from gene expression; estimate AUC on new patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Assay plate can be associated with both outcome and expression, so a pooled
cross-validated AUC can reward recognising the plate. Here instead:
  * model: L2-penalised linear regression with plate fixed effects (genes
    and outcome are centred within each training plate), so plate
    differences cannot be learned as if they were biology;
  * validation: each plate is held out in turn, and AUC only compares
    progressors with non-progressors on the same held-out plate;
  * null: outcomes are permuted within plate and everything is refitted.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

N_PERM = 2000
RIDGE = 1.0  # penalty relative to the mean kernel diagonal; fixed, not tuned


def load(path):
    d = pd.read_csv(path)
    X = d[[c for c in d.columns if c.startswith("gene_")]].to_numpy(float)
    med = np.nan_to_num(np.nanmedian(X, axis=0))
    X = np.where(np.isnan(X), med, X)
    plate = d["sample_id"].astype(str).str.rsplit("-", n=1).str[0].to_numpy()
    return X, d["outcome"].to_numpy(int), plate


def centre(M, plate):
    M = M.astype(float).copy()
    for p in np.unique(plate):
        M[plate == p] -= M[plate == p].mean(axis=0)
    return M


def smoother(Xtr, ptr, Xte):
    """Matrix mapping plate-centred training outcomes to test scores."""
    Z = centre(Xtr, ptr)
    sd = Z.std(axis=0)
    sd[sd < 1e-12] = np.inf
    Z = Z / sd
    # A constant shift of the held-out plate does not alter its own ranking.
    T = (Xte - Xte.mean(axis=0)) / sd
    K = Z @ Z.T
    lam = RIDGE * np.trace(K) / len(K)
    return T @ Z.T @ np.linalg.inv(K + lam * np.eye(len(K)))


def folds(X, plate, seed=0):
    """Leave-one-plate-out; repeated 5-fold if there is only one plate."""
    ps = np.unique(plate)
    if len(ps) > 1:
        parts = [(plate != p, plate == p) for p in ps]
    else:
        parts = []
        rng = np.random.default_rng(seed)
        for _ in range(5):
            f = rng.permutation(np.arange(len(plate)) % 5)
            parts += [(f != k, f == k) for k in range(5)]
    return [(tr, te, smoother(X[tr], plate[tr], X[te])) for tr, te in parts]


def evaluate(y, plate, fs):
    """Same-plate AUC pooled over held-out plates, weighted by pair count."""
    wins = pairs = 0.0
    per = []
    for tr, te, H in fs:
        s, yt = H @ centre(y[tr], plate[tr]), y[te]
        n1, n0 = (yt == 1).sum(), (yt == 0).sum()
        if n1 == 0 or n0 == 0:
            continue
        w = rankdata(s)[yt == 1].sum() - n1 * (n1 + 1) / 2
        wins += w
        pairs += n1 * n0
        per.append(round(float(w / (n1 * n0)), 3))
    return (wins / pairs if pairs else 0.5), per


def main(inp, out):
    X, y, plate = load(inp)
    fs = folds(X, plate)
    auc, per = evaluate(y, plate, fs)

    rng = np.random.default_rng(0)
    groups = [np.flatnonzero(plate == p) for p in np.unique(plate)]
    null = np.empty(N_PERM)
    for b in range(N_PERM):
        yp = y.copy()
        for g in groups:
            yp[g] = y[rng.permutation(g)]
        null[b] = evaluate(yp, plate, fs)[0]
    pval = (1 + (null >= auc).sum()) / (N_PERM + 1)

    print(pd.crosstab(plate, y, rownames=["plate"], colnames=["outcome"]))
    print(f"AUC {auc:.3f}; per held-out plate {per}")
    print(f"within-plate permutation: null {null.mean():.3f} "
          f"+/- {null.std():.3f}, p = {pval:.4f}")
    with open(out, "w") as fh:
        json.dump({"auc": round(float(auc), 4)}, fh)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
