"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Predict `outcome` from gene expression and estimate the AUC for new patients.

Assay plate (prefix of sample_id) can be associated with both expression and
outcome, so a naive CV AUC may only measure plate. Therefore:
  * folds are stratified by plate x outcome;
  * genes and outcome are centred by plate using training patients only, so the
    model cannot learn plate differences;
  * AUC counts only progressor/non-progressor pairs from the SAME plate. The model
    is linear, so a plate offset in a test sample cannot affect that ranking.
All gene selection and scaling happens inside the training folds.
The model is fixed in advance: the average of ridge regression on all genes and a
correlation-weighted score of the top 20 genes. No tuning, so no selection bias.
"""
import json
import sys

import numpy as np
import pandas as pd

FOLDS, REPEATS, PERMS, TOP = 5, 20, 200, 20


def load(path):
    d = pd.read_csv(path)
    d = d[d["outcome"].notna()].reset_index(drop=True)
    X = d[[c for c in d.columns if c.startswith("gene_")]].to_numpy(float)
    if np.isnan(X).any():
        X = np.where(np.isnan(X), np.nan_to_num(np.nanmedian(X, axis=0)), X)
    plate = pd.factorize(d["sample_id"].astype(str).str.split("-").str[0])[0]
    return X, d["outcome"].to_numpy(int), plate


def make_folds(y, plate, rng):
    fold = np.empty(len(y), int)
    start = 0
    for g in np.unique(plate):
        for c in (0, 1):
            i = rng.permutation(np.flatnonzero((plate == g) & (y == c)))
            fold[i] = (start + np.arange(len(i))) % FOLDS
            start += len(i)
    return fold


def fit(X, y, plate):
    """Linear gene weights learned from within-plate differences only."""
    Z, r = X.copy(), y.astype(float)
    for g in np.unique(plate):
        m = plate == g
        Z[m] -= Z[m].mean(0)
        r[m] -= r[m].mean()
    sd = Z.std(0)
    sd[sd < 1e-9] = np.inf
    Z /= sd
    K = Z @ Z.T
    ridge = Z.T @ np.linalg.solve(K + np.trace(K) / len(y) * np.eye(len(y)), r)
    cov = Z.T @ r
    top = np.argsort(-np.abs(cov))[:TOP]
    sparse = np.zeros_like(cov)
    sparse[top] = cov[top]
    w = np.zeros_like(cov)
    for v in (ridge, sparse):
        norm = np.linalg.norm(v)
        if norm > 0:
            w += v / norm
    return w / sd


def pair_counts(score, y, plate):
    wins = n = 0.0
    for g in np.unique(plate):
        a, b = score[(plate == g) & (y == 1)], score[(plate == g) & (y == 0)]
        diff = a[:, None] - b[None, :]
        wins += (diff > 0).sum() + 0.5 * (diff == 0).sum()
        n += diff.size
    return wins, n


def cv_auc(X, y, plate, repeats, rng):
    """Out-of-fold AUC; pairs are compared within a plate and within a fold."""
    wins = n = 0.0
    for _ in range(repeats):
        fold = make_folds(y, plate, rng)
        for k in range(FOLDS):
            te = fold == k
            if not te.any() or te.all():
                continue
            w = fit(X[~te], y[~te], plate[~te])
            a, b = pair_counts(X[te] @ w, y[te], plate[te])
            wins, n = wins + a, n + b
    if n == 0:
        raise ValueError("no within-plate outcome pairs: plate and outcome are inseparable")
    return wins / n


def permute(y, plate, rng):
    y = y.copy()
    for g in np.unique(plate):
        m = plate == g
        y[m] = rng.permutation(y[m])
    return y


def main(src, dst):
    X, y, plate = load(src)
    rng = np.random.default_rng(0)
    auc = cv_auc(X, y, plate, REPEATS, rng)
    with open(dst, "w") as f:
        json.dump({"auc": round(float(auc), 4)}, f)
    # Diagnostic only. The null uses fewer CV repeats, so it is slightly wider
    # than the null of the reported AUC (approximate p-value).
    null = np.array([cv_auc(X, permute(y, plate, rng), plate, 3, rng)
                     for _ in range(PERMS)])
    p = (1 + (null >= auc).sum()) / (1 + PERMS)
    print(f"AUC {auc:.3f}; within-plate permutation null {null.mean():.3f} "
          f"(sd {null.std():.3f}), p = {p:.3f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
