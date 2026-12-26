#!/usr/bin/env python3
"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC for predicting `outcome` from gene expression in NEW patients.
Rows from the same individual are inferred from expression (no column records
it) and are never split between training and test data.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

N_PC = 10          # shared components (biology / batch) removed before matching
SAME_PERSON = 0.22  # residual correlation above which samples are linked
N_REPEATS = 10
N_PERM = 200


def infer_individuals(X):
    """Cluster samples by residual expression profile. Does not see the outcome."""
    n = len(X)
    sd = X.std(0)
    Z = (X[:, sd > 0] - X[:, sd > 0].mean(0)) / sd[sd > 0]
    k = min(N_PC, n // 8)
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    R = Z - (U[:, :k] * S[:k]) @ Vt[:k]
    D = np.clip(1 - np.corrcoef(R), 0, 2)
    np.fill_diagonal(D, 0)
    tree = linkage(squareform((D + D.T) / 2, checks=False), "average")
    return fcluster(tree, 1 - SAME_PERSON, criterion="distance")


def make_splits(X, y, groups):
    n_min = min(len(np.unique(groups[y == c])) for c in (0, 1))
    n_folds = max(2, min(5, n_min))
    return [list(StratifiedGroupKFold(n_folds, shuffle=True, random_state=r)
                 .split(X, y, groups)) for r in range(N_REPEATS)]


def cv_scores(X, y, splits):
    """Out-of-fold probabilities. Scaling is fitted on the training fold only."""
    pred = np.full(len(y), 0.5)
    for train, test in splits:
        if len(np.unique(y[train])) < 2:
            continue
        sc = StandardScaler().fit(X[train])
        A, B = sc.transform(X[train]), sc.transform(X[test])
        # Rotate into the training row space: same L2 solution, much faster.
        _, _, Vt = np.linalg.svd(A, full_matrices=False)
        model = LogisticRegression(C=0.001, max_iter=5000).fit(A @ Vt.T, y[train])
        pred[test] = model.predict_proba(B @ Vt.T)[:, 1]
    return pred


def permutation_p(X, y, groups, splits, observed):
    """Shuffle outcomes between individuals (of equal sample count)."""
    rng = np.random.default_rng(0)
    ids = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in ids]
    size = np.array([len(m) for m in members])
    label = np.array([int(round(y[m].mean())) for m in members])
    # Precompute the rotated folds once; only the labels change.
    folds = []
    for train, test in splits:
        sc = StandardScaler().fit(X[train])
        A, B = sc.transform(X[train]), sc.transform(X[test])
        _, _, Vt = np.linalg.svd(A, full_matrices=False)
        folds.append((train, test, A @ Vt.T, B @ Vt.T))
    null = []
    for _ in range(N_PERM):
        new = label.copy()
        for s in np.unique(size):
            new[size == s] = rng.permutation(label[size == s])
        yp = np.empty_like(y)
        for m, v in zip(members, new):
            yp[m] = v
        pred = np.full(len(y), 0.5)
        for train, test, A, B in folds:
            if len(np.unique(yp[train])) == 2:
                model = LogisticRegression(C=0.001, max_iter=1000, tol=1e-3)
                pred[test] = model.fit(A, yp[train]).decision_function(B)
        null.append(roc_auc_score(yp, pred))
    # Compare like with like: a single CV repeat on both sides.
    return (1 + np.sum(np.array(null) >= observed)) / (1 + N_PERM)


def bootstrap_ci(y, preds, groups, n_boot=2000):
    """Resample individuals, not rows."""
    rng = np.random.default_rng(1)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    out = []
    for _ in range(n_boot):
        idx = np.concatenate([members[i] for i in
                              rng.integers(len(members), size=len(members))])
        if len(np.unique(y[idx])) == 2:
            out.append(roc_auc_score(y[idx], preds[idx]))
    return np.percentile(out, [2.5, 97.5])


def main(inp, outp):
    df = pd.read_csv(inp)
    genes = df.filter(regex=r"^gene_")
    y = df["outcome"].to_numpy().astype(int)
    X = genes.to_numpy(float)
    if np.isnan(X).any():  # per-gene median, outcome not used
        X = np.where(np.isnan(X), np.nan_to_num(np.nanmedian(X, axis=0)), X)

    groups = infer_individuals(X)
    splits = make_splits(X, y, groups)
    preds = [cv_scores(X, y, s) for s in splits]
    aucs = [roc_auc_score(y, p) for p in preds]
    auc = float(np.mean(aucs))
    lo, hi = bootstrap_ci(y, np.mean(preds, axis=0), groups)
    p = permutation_p(X, y, groups, splits[0], aucs[0])

    g = pd.Series(y).groupby(groups).agg(["size", "nunique"])
    print(f"samples={len(y)} inferred individuals={len(g)} "
          f"sizes={g['size'].value_counts().sort_index().to_dict()} "
          f"mixed-outcome groups={(g['nunique'] > 1).sum()}")
    print(f"grouped CV AUC={auc:.3f} (repeat sd {np.std(aucs):.3f}) "
          f"95% CI {lo:.3f}-{hi:.3f} permutation p={p:.3f}")

    with open(outp, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
