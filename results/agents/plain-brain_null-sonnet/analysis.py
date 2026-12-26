"""Predict `outcome` from gene expression and estimate the AUC on NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The file has no donor column, but one person can contribute several samples (e.g. several
brain regions). Ordinary cross-validation then puts the same person in training and test,
and the model scores well by recognising the person. So donors are first inferred from
expression similarity (labels are not used), and each inferred donor stays in one fold.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

SEED = 0
N_REPEATS = 20      # repeats of 5-fold CV behind the reported AUC
N_PERM = 500        # label shuffles (between donors) for the p-value
PERM_REPEATS = 5
C = 0.001           # fixed in advance: strong L2 shrinkage, nothing tuned on the data
N_REMOVE = 10       # shared components removed before matching donors
MATCH_R = 0.25      # average within-group correlation needed to call samples one donor


def load(path):
    d = pd.read_csv(path)
    genes = d[[c for c in d.columns if c.startswith("gene_")]]
    X = genes.fillna(genes.median()).fillna(0).to_numpy(float)
    return X, d["outcome"].to_numpy(int)


def infer_donors(X):
    n = len(X)
    sd = X.std(0)
    Z = (X - X.mean(0))[:, sd > 0] / sd[sd > 0]
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    k = min(N_REMOVE, n // 10)
    R = np.corrcoef(Z - (U[:, :k] * S[:k]) @ Vt[:k])
    D = np.clip(1 - (R + R.T) / 2, 0, 2)
    np.fill_diagonal(D, 0)
    tree = linkage(squareform(D, checks=False), "average")
    # Tighten the threshold if it would merge implausibly many samples into one "donor".
    for r in np.arange(MATCH_R, 1.0, 0.025):
        groups = fcluster(tree, 1 - r, "distance")
        if np.bincount(groups).max() <= max(8, n // 20):
            break
    return groups


def auc(y, p):
    n1 = y.sum()
    return (rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def make_folds(y, groups, repeats):
    """Return repeats x folds of (train, test, basis_train, basis_test).

    Standardise on the training fold, then rotate into the training samples' own space:
    L2 logistic regression gives identical predictions there and fits far faster.
    """
    if groups is None:
        smallest = np.bincount(y).min()
    else:
        smallest = min(len(np.unique(groups[y == c])) for c in (0, 1))
    k = int(min(5, smallest))
    if k < 2:
        raise ValueError("need at least two donors in each outcome class")
    out = []
    for rep in range(repeats):
        cls = StratifiedKFold if groups is None else StratifiedGroupKFold
        cv = cls(k, shuffle=True, random_state=SEED + rep)
        out.append(list(cv.split(y, y, groups)))
    return out


def rotate(X, folds):
    out = []
    for rep in folds:
        rows = []
        for tr, te in rep:
            mu, sd = X[tr].mean(0), X[tr].std(0)
            sd[sd == 0] = 1
            A, B = (X[tr] - mu) / sd, (X[te] - mu) / sd
            U, S, Vt = np.linalg.svd(A, full_matrices=False)
            rows.append((tr, te, U * S, B @ Vt.T))
        out.append(rows)
    return out


def cv_predict(y, rotated):
    preds = []
    for rep in rotated:
        p = np.full(len(y), y.mean())
        for tr, te, A, B in rep:
            if len(np.unique(y[tr])) == 2:
                m = LogisticRegression(C=C, max_iter=2000).fit(A, y[tr])
                p[te] = m.decision_function(B)
        preds.append(p)
    return preds


def mean_auc(y, preds):
    return float(np.mean([auc(y, p) for p in preds]))


def permutation_p(y, groups, rotated):
    ids, inv = np.unique(groups, return_inverse=True)
    donor_y = np.array([int(round(y[inv == i].mean() + 1e-9)) for i in range(len(ids))])
    rng = np.random.default_rng(SEED)
    subset = rotated[:PERM_REPEATS]
    observed = mean_auc(y, cv_predict(y, subset))
    null = []
    for _ in range(N_PERM):
        yp = rng.permutation(donor_y)[inv]
        null.append(mean_auc(yp, cv_predict(yp, subset)))
    null = np.array(null)
    return (1 + (null >= observed).sum()) / (1 + len(null)), null


def bootstrap_ci(y, groups, preds, n=1000):
    """95% interval from resampling donors (not samples)."""
    rng = np.random.default_rng(SEED)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    stats = []
    while len(stats) < n:
        idx = np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
        if 0 < y[idx].sum() < len(idx):
            stats.append(np.mean([auc(y[idx], p[idx]) for p in preds[:5]]))
    return np.percentile(stats, [2.5, 97.5])


def main(inp, outp):
    X, y = load(inp)
    groups = infer_donors(X)
    sizes = np.bincount(np.bincount(groups)[1:])
    mixed = sum(0 < y[groups == g].mean() < 1 for g in np.unique(groups))

    rotated = rotate(X, make_folds(y, groups, N_REPEATS))
    preds = cv_predict(y, rotated)
    result = mean_auc(y, preds)
    naive = mean_auc(y, cv_predict(y, rotate(X, make_folds(y, None, 5))))
    lo, hi = bootstrap_ci(y, groups, preds)
    p, null = permutation_p(y, groups, rotated)

    print(f"samples {len(y)}, inferred donors {len(np.unique(groups))}, "
          f"group sizes { {i: int(c) for i, c in enumerate(sizes) if c} }, mixed-outcome groups {mixed}")
    print(f"AUC, donors kept together: {result:.3f}  (95% CI {lo:.3f}-{hi:.3f})")
    print(f"AUC, ordinary CV (leaks donors, do not use): {naive:.3f}")
    print(f"permutation p = {p:.3f}; null mean {null.mean():.3f}, 95th pct {np.quantile(null, .95):.3f}")
    with open(outp, "w") as f:
        json.dump({"auc": round(result, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
