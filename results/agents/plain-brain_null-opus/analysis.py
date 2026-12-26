"""Donor-grouped cross-validated AUC for outcome ~ gene expression.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The table holds several samples (brain regions) from the same person but has no
person ID. Samples from one person look alike, so ordinary CV recognises people
rather than disease. Donors are therefore inferred from expression (labels are
never used for this) and each donor is kept entirely in one fold.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_REPEATS = 20
N_FOLDS = 5


def _cluster(features, threshold):
    """Average-linkage clusters of rows whose mean correlation exceeds threshold."""
    dist = 1 - np.corrcoef(features)
    dist = (dist + dist.T) / 2
    np.fill_diagonal(dist, 0)
    tree = linkage(squareform(dist, checks=False), "average")
    return fcluster(tree, 1 - threshold, "distance")


def infer_donors(X, n_pcs=10, n_genes=300, n_iter=3):
    """Group samples by person, using expression only."""
    sd = X.std(0)
    Z = (X[:, sd > 0] - X[:, sd > 0].mean(0)) / sd[sd > 0]
    # Remove broad shared variation (tissue quality, cell mix) that links people.
    k = min(n_pcs, len(Z) // 10)
    u, s, vt = np.linalg.svd(Z, full_matrices=False)
    R = Z - (u[:, :k] * s[:k]) @ vt[:k]
    groups = _cluster(R, 0.30)
    # Refine on the genes most stable within a person (sex, genotype-driven).
    for _ in range(n_iter):
        within, df = np.zeros(R.shape[1]), 0
        for g in np.unique(groups):
            r = R[groups == g]
            if len(r) > 1:
                within += ((r - r.mean(0)) ** 2).sum(0)
                df += len(r) - 1
        if df < 10:  # essentially no repeated people
            break
        ratio = within / df / (R.var(0) + 1e-12)
        groups = _cluster(R[:, np.argsort(ratio)[:n_genes]], 0.40)
    return groups


def make_model():
    return make_pipeline(
        StandardScaler(),
        PCA(n_components=0.9, svd_solver="full"),
        LogisticRegression(C=0.01, max_iter=2000),
    )


def grouped_cv_auc(X, y, groups, model=make_model, n_repeats=N_REPEATS):
    """Mean over repeats of the within-fold AUC, on donors unseen in training."""
    aucs = []
    for seed in range(n_repeats):
        cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
        for tr, te in cv.split(X, y, groups):
            if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
                continue
            p = model().fit(X[tr], y[tr]).decision_function(X[te])
            aucs.append(roc_auc_score(y[te], p))
    return float(np.mean(aucs))


def load(path):
    df = pd.read_csv(path)
    X = df[[c for c in df.columns if c.startswith("gene_")]].to_numpy(float)
    med = np.nan_to_num(np.nanmedian(X, axis=0))
    X = np.where(np.isnan(X), med, X)
    return X, df["outcome"].to_numpy(int)


def main():
    X, y = load(sys.argv[1])
    donors = infer_donors(X)
    auc = grouped_cv_auc(X, y, donors)
    with open(sys.argv[2], "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)
    print(f"samples={len(y)} inferred_donors={len(np.unique(donors))} auc={auc:.3f}")


if __name__ == "__main__":
    main()
