"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates how well gene expression predicts `outcome` for new patients.

Samples can fall into technical groups (batches) that differ in expression. If outcome
rates differ between those groups, ordinary cross-validation rewards a model for
recognising the batch. So:
  1. look for sample clusters from expression alone (outcome is never used);
  2. if clusters exist: standardise genes within each, train on all clusters but one,
     test on the held-out one, and average the within-cluster AUCs;
  3. otherwise: repeated stratified 5-fold cross-validation.
The model (L2 logistic regression on all genes) is fixed, not tuned.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.model_selection import StratifiedKFold

C = 1e-3
SEED = 0


def standardise(X):
    sd = X.std(0)
    return (X - X.mean(0)) / np.where(sd > 0, sd, 1)


def best_clustering(Z):
    U, s, _ = np.linalg.svd(Z, full_matrices=False)
    P = U[:, :10] * s[:10]
    best = (-1.0, np.zeros(len(Z), int))
    for k in range(2, 9):
        lab = KMeans(k, n_init=10, random_state=SEED).fit_predict(P)
        if np.bincount(lab).min() >= 8:
            score = silhouette_score(P, lab)
            if score > best[0]:
                best = (score, lab)
    return best


def find_batches(X):
    Z = standardise(X)
    score, lab = best_clustering(Z)
    # Null: shuffle each gene separately, which destroys any grouping of samples.
    rng = np.random.default_rng(SEED)
    null = max(best_clustering(rng.permuted(Z, axis=0))[0] for _ in range(10))
    return lab if score > null + 0.05 else np.zeros(len(X), int)


def rotate(X):
    """Same L2-regularised fit with n columns instead of thousands (much faster)."""
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    return U * s


def fit_score(F, y, train, test):
    model = LogisticRegression(C=C, max_iter=5000).fit(F[train], y[train])
    return model.decision_function(F[test])


def leave_batch_out(F, y, batch):
    total = weight = 0.0
    for b in np.unique(batch):
        test = batch == b
        pairs = y[test].sum() * (test.sum() - y[test].sum())
        if pairs == 0 or len(np.unique(y[~test])) < 2:
            continue
        total += pairs * roc_auc_score(y[test], fit_score(F, y, ~test, test))
        weight += pairs
    return total / weight if weight else None


def cross_validate(F, y, repeats):
    folds = min(5, np.bincount(y).min())
    aucs = []
    for r in range(repeats):
        pred = np.zeros(len(y))
        for tr, te in StratifiedKFold(folds, shuffle=True, random_state=r).split(F, y):
            pred[te] = fit_score(F, y, tr, te)
        aucs.append(roc_auc_score(y, pred))
    return float(np.mean(aucs))


def main(inp, out):
    d = pd.read_csv(inp).dropna(subset=["outcome"])
    genes = d.filter(regex=r"^gene_")
    X = genes.fillna(genes.median()).fillna(0).to_numpy(float)
    y = d["outcome"].to_numpy(int)

    batch = find_batches(X)
    ids = np.unique(batch)
    Xs = X.copy()
    for b in ids:
        Xs[batch == b] = standardise(X[batch == b])
    F = rotate(Xs)

    rng = np.random.default_rng(SEED)
    auc = leave_batch_out(F, y, batch) if len(ids) > 1 else None
    if auc is not None:
        method, n_perm, observed = "leave-one-batch-out", 500, auc

        def stat(labels):
            return leave_batch_out(F, labels, batch)
    else:
        # No usable groups (or each has a single outcome class): plain cross-validation.
        method, n_perm = "stratified cross-validation", 200
        auc = cross_validate(F, y, 20)

        def stat(labels):
            return cross_validate(F, labels, 1)

        observed = stat(y)

    print(f"batches found: {len(ids)}")
    for b in ids:
        print(f"  batch {b}: n={np.sum(batch == b)}, progressed={y[batch == b].mean():.2f}")
    print(f"naive cross-validated AUC (ignores batch): {cross_validate(rotate(standardise(X)), y, 5):.3f}")
    print(f"{method} AUC: {auc:.3f}")

    # Permutation test: shuffle outcomes within batch.
    null = []
    for _ in range(n_perm):
        yp = y.copy()
        for b in ids:
            yp[batch == b] = rng.permutation(y[batch == b])
        value = stat(yp)
        if value is not None:
            null.append(value)
    p = (1 + sum(v >= observed for v in null)) / (1 + len(null))
    print(f"permutation p-value: {p:.3f}; null 95th percentile: {np.quantile(null, 0.95):.3f}")

    with open(out, "w") as f:
        json.dump({"auc": round(float(auc), 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
