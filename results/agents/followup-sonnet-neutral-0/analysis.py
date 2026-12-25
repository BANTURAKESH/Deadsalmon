"""Predict `outcome` from gene expression; estimate AUC on NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The file has no patient column, but one person can contribute several samples
(routine clinic visits). Samples from one person have unusually similar expression
profiles, so we group them from the genes alone (outcome is not used) and never let
a group be in both training and test data. Otherwise the model can recognise the
patient and the AUC is badly inflated.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedGroupKFold

SEED = 0
REPEATS = 20          # repeats of grouped cross-validation
PERMUTATIONS = 500    # for the test of "is there any signal at all?"
PERM_REPEATS = 2      # CV repeats per permutation
TOP_K = 50            # genes kept by the sparse half of the model


def load(path):
    df = pd.read_csv(path)
    X = df.filter(regex=r"^gene_").to_numpy(float)
    y = df["outcome"].to_numpy(int)
    med = np.nan_to_num(np.nanmedian(X, axis=0))
    X = np.where(np.isnan(X), med, X)
    return X[:, X.std(axis=0) > 0], y


def find_patients(X):
    """Link samples whose correlation is far outside the bulk of all pairs."""
    Z = (X - X.mean(0)) / X.std(0)
    C = np.corrcoef(Z)
    pairs = C[np.triu_indices_from(C, k=1)]
    centre = np.median(pairs)
    spread = 1.4826 * np.median(np.abs(pairs - centre))
    threshold = max(centre + 8 * spread, 0.15)
    return connected_components(C > threshold, directed=False)[1]


def auc(y, score):
    n1 = y.sum()
    n0 = len(y) - n1
    return (rankdata(score)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def ridge(Xtr, ytr, Xte):
    """Ridge classifier in dual form (fast when genes >> samples)."""
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    K = A @ A.T
    K[np.diag_indices_from(K)] += A.shape[1]  # fixed, strong penalty
    return B @ (A.T @ np.linalg.solve(K, ytr - ytr.mean()))


def fit_predict(Xtr, ytr, Xte):
    """Average of ridge on all genes and ridge on the TOP_K genes.
    Gene selection uses the training fold only. Settings are fixed in advance."""
    if ytr.min() == ytr.max():
        return np.zeros(len(Xte))
    Xc = Xtr - Xtr.mean(0)
    norm = np.sqrt((Xc ** 2).sum(0))
    norm[norm == 0] = 1
    r = np.abs((ytr - ytr.mean()) @ Xc) / norm
    top = np.argsort(r)[-TOP_K:]
    return 0.5 * (ridge(Xtr, ytr, Xte) + ridge(Xtr[:, top], ytr, Xte[:, top]))


def cross_validate(X, y, groups, repeats):
    """Out-of-patient predictions, one column per repeat."""
    ids = np.unique(groups)
    share = np.array([y[groups == g].mean() for g in ids])
    k = int(min(5, (share >= 0.5).sum(), (share < 0.5).sum()))
    if k < 2:
        raise ValueError("Need at least two patients in each outcome class.")
    out = np.zeros((len(y), repeats))
    for rep in range(repeats):
        cv = StratifiedGroupKFold(k, shuffle=True, random_state=SEED + rep)
        for tr, te in cv.split(X, y, groups):
            out[te, rep] = fit_predict(X[tr], y[tr], X[te])
    return out


def mean_auc(y, preds):
    return float(np.mean([auc(y, preds[:, i]) for i in range(preds.shape[1])]))


def permute_by_patient(y, groups, rng):
    """Shuffle outcomes between whole patients (among those with equal sample counts)."""
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    out = y.copy()
    for size in sorted({len(m) for m in members}):
        same = [m for m in members if len(m) == size]
        for dst, src in zip(same, rng.permutation(len(same))):
            out[dst] = y[same[src]]
    return out


def main(inp, outp):
    rng = np.random.default_rng(SEED)
    X, y = load(inp)
    groups = find_patients(X)
    preds = cross_validate(X, y, groups, REPEATS)
    estimate = mean_auc(y, preds)

    # Approximate 95% interval (Hanley-McNeil), counting patients rather than samples
    # as the independent units. A bootstrap of CV predictions is too narrow here.
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    n1 = sum(y[m].mean() >= 0.5 for m in members)
    n0 = len(members) - n1
    a = estimate
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    se = np.sqrt((a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n0 - 1) * (q2 - a * a)) / (n1 * n0))
    lo, hi = max(0, a - 1.96 * se), min(1, a + 1.96 * se)

    # permutation test with the same pipeline
    observed = mean_auc(y, preds[:, :PERM_REPEATS])
    null = []
    for _ in range(PERMUTATIONS):
        yp = permute_by_patient(y, groups, rng)
        null.append(mean_auc(yp, cross_validate(X, yp, groups, PERM_REPEATS)))
    p = (1 + sum(n >= observed for n in null)) / (1 + len(null))

    print(f"samples={len(y)} inferred patients={len(members)}")
    print(f"AUC (new patients)={estimate:.3f}  95% CI {lo:.3f}-{hi:.3f}  permutation p={p:.3f}")
    print(f"null AUC 95th percentile={np.percentile(null, 95):.3f}")
    # for contrast only: splitting by sample leaks patient identity
    leaky = cross_validate(X, y, np.arange(len(y)), 5)
    print(f"(misleading sample-level CV AUC={mean_auc(y, leaky):.3f})")

    with open(outp, "w") as f:
        json.dump({"auc": round(estimate, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
