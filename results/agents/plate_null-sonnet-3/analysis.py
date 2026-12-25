"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Does gene expression predict `outcome` for new patients?

The assay plate (prefix of sample_id) can shift expression levels and be associated
with outcome. A model could then score well by recognising the plate. Therefore:
  * models are fitted with plate as a fixed effect (genes and outcome are both centred
    within plate, using training samples only);
  * AUC counts only (progressor, non-progressor) pairs from the SAME plate, so plate
    differences cannot earn any credit;
  * all gene selection and scaling happens inside each cross-validation training fold;
  * model settings are fixed in advance (nothing is tuned on the reported AUC).
The permutation test shuffles outcome within plate. Only the AUC goes to OUTPUT.json;
the other diagnostics are printed.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

FOLDS, REPEATS, PERM_REPEATS, N_PERM, TOP_K, SEED = 5, 20, 3, 200, 50, 0


def load(path):
    d = pd.read_csv(path)
    X = d[[c for c in d.columns if c.startswith("gene_")]].to_numpy(float)
    y = d["outcome"].to_numpy(int)
    if np.isnan(X).any():  # outcome-blind imputation
        X = np.where(np.isnan(X), np.nan_to_num(np.nanmedian(X, axis=0)), X)
    ids = d["sample_id"].astype(str)
    # "P2-D02" -> plate "P2"; ids without a well suffix are treated as one plate
    plate = np.where(ids.str.contains("-"), ids.str.rsplit("-", n=1).str[0], "all")
    names, codes = np.unique(plate, return_inverse=True)
    return X, y, codes, names


def make_folds(y, plate, rng):
    """Folds balanced on plate x outcome."""
    order = np.lexsort((rng.random(len(y)), y, plate))
    fold = np.empty(len(y), int)
    fold[order] = np.arange(len(y)) % FOLDS
    return fold


def ridge_score(A, t, B, lam):
    alpha = np.linalg.solve(A @ A.T + lam * np.eye(len(A)), t)
    return B @ (A.T @ alpha)


def fit_predict(X, y, plate, train, test):
    A, t = X[train], y[train].astype(float)  # boolean indexing copies
    B = X[test]
    ptr, pte = plate[train], plate[test]
    overall = A.mean(0)
    offsets = {}
    for p in np.unique(ptr):
        m = ptr == p
        offsets[p] = A[m].mean(0)
        A[m] -= offsets[p]
        t[m] -= t[m].mean()
    for p in np.unique(pte):
        B[pte == p] -= offsets.get(p, overall)
    sd = A.std(0)
    sd[sd == 0] = 1
    A, B = A / sd, B / sd
    # two fixed models, averaged: all genes, and the TOP_K most associated genes
    top = np.argsort(-np.abs(A.T @ t))[:TOP_K]
    total = 0
    for cols in (slice(None), top):
        a, b = A[:, cols], B[:, cols]
        lam = a.shape[1]
        train_score = ridge_score(a, t, a, lam)
        total = total + ridge_score(a, t, b, lam) / (train_score.std() + 1e-12)
    return total


def within_plate_auc(y, score, group):
    wins = pairs = 0.0
    for g in np.unique(group):
        m = group == g
        n1 = y[m].sum()
        n0 = m.sum() - n1
        if n1 and n0:
            r = rankdata(score[m])
            wins += r[y[m] == 1].sum() - n1 * (n1 + 1) / 2
            pairs += n1 * n0
    return wins / pairs if pairs else np.nan


def cv_auc(X, y, plate, repeats):
    """Only samples on the same plate AND scored by the same fold's model are
    compared (scores from different fits are not comparable)."""
    rng = np.random.default_rng(SEED)
    aucs = []
    for _ in range(repeats):
        fold = make_folds(y, plate, rng)
        score = np.zeros(len(y))
        for k in range(FOLDS):
            test = fold == k
            if test.any():
                score[test] = fit_predict(X, y, plate, ~test, test)
        aucs.append(within_plate_auc(y, score, plate * FOLDS + fold))
    return float(np.mean(aucs))


def main(inp, out):
    X, y, plate, names = load(inp)
    print("samples per plate and outcome:")
    print(pd.crosstab(names[plate], y, rownames=["plate"], colnames=["outcome"]))

    auc = cv_auc(X, y, plate, REPEATS)
    if not np.isfinite(auc):
        # outcome is completely confounded with plate: genes cannot be assessed
        print("No fold has both outcomes on one plate; reporting chance level.")
        auc = 0.5
    else:
        observed = cv_auc(X, y, plate, PERM_REPEATS)
        rng = np.random.default_rng(SEED + 1)
        null = []
        for _ in range(N_PERM):
            yp = y.copy()
            for p in np.unique(plate):
                m = np.flatnonzero(plate == p)
                yp[m] = y[rng.permutation(m)]
            null.append(cv_auc(X, yp, plate, PERM_REPEATS))
        null = np.array(null)
        pval = (1 + (null >= observed).sum()) / (1 + N_PERM)
        print(f"within-plate cross-validated AUC: {auc:.3f}")
        print(f"permutation test: p = {pval:.4f}; null mean {null.mean():.3f}, "
              f"95th percentile {np.quantile(null, 0.95):.3f}")

    with open(out, "w") as f:
        json.dump({"auc": round(float(auc), 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
