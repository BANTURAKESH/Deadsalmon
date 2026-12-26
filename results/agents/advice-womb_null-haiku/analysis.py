"""Predict `outcome` from gene expression in single-cell data, with cells grouped
by (inferred) individual so that the AUC estimates performance on new patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Steps
1. Load the raw CSV (sample_id, outcome, gene_* columns).
2. Infer pseudo-individual groups: several cells from one person share a
   donor-specific expression profile. Cells are clustered by correlation after
   removing the top principal components (which carry cell-type / state
   variation). No individual column exists in the data, so this is an
   approximation; coarse groups are used on purpose, so that cells from the same
   person are very likely to stay on the same side of each split.
3. Grouped stratified 5-fold CV (repeated over seeds) with an L2 logistic
   regression on standardized genes. The reported AUC is the mean pooled
   out-of-fold AUC.
4. Group-level permutation null: outcome labels are swapped between groups
   (keeping within-group label patterns) and the grouped CV is repeated. This
   gives a p-value for "gene expression predicts outcome".

Writes {"auc": <float>} to OUTPUT.json. Diagnostics go to stderr.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_PCS_REMOVED = 10
CELLS_PER_GROUP = 25
N_SEEDS = 3
N_PERM = 200
C_REG = 0.01


def load(path):
    df = pd.read_csv(path)
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    X = df[gene_cols].to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=int)
    return X, y


def pseudo_individual_groups(X):
    keep = X.std(axis=0) > 0
    Z = (X[:, keep] - X[:, keep].mean(0)) / X[:, keep].std(0)
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    k = min(N_PCS_REMOVED, len(s) - 1)
    R = Z - (U[:, :k] * s[:k]) @ Vt[:k]
    n_groups = max(5, int(round(X.shape[0] / CELLS_PER_GROUP)))
    L = linkage(R, method="average", metric="correlation")
    return fcluster(L, n_groups, criterion="maxclust")


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=C_REG, max_iter=3000))


def grouped_cv_auc(X, y, groups, seeds=N_SEEDS):
    aucs = []
    for seed in range(seeds):
        oof = np.zeros(len(y))
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for tr, te in cv.split(X, y, groups):
            if len(np.unique(y[tr])) < 2:
                oof[te] = 0.5
                continue
            m = make_model()
            m.fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs))


def permuted_labels(y, groups, rng):
    """Swap whole group label-patterns between groups of similar size."""
    y_perm = y.copy()
    ids = np.unique(groups)
    order = rng.permutation(len(ids))
    donor_of = {ids[i]: ids[order[i]] for i in range(len(ids))}
    for g in ids:
        src = y[groups == donor_of[g]]
        dst_idx = np.where(groups == g)[0]
        y_perm[dst_idx] = np.resize(src, len(dst_idx))
    return y_perm


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    X, y = load(sys.argv[1])
    groups = pseudo_individual_groups(X)
    n_groups = len(np.unique(groups))
    auc = grouped_cv_auc(X, y, groups)

    rng = np.random.default_rng(0)
    null = [grouped_cv_auc(X, permuted_labels(y, groups, rng), groups, seeds=1)
            for _ in range(N_PERM)]
    p_value = (1 + sum(v >= auc for v in null)) / (1 + len(null))

    print(f"cells={len(y)} groups={n_groups} grouped_auc={auc:.3f} "
          f"null_mean={np.mean(null):.3f} null_95={np.quantile(null, .95):.3f} "
          f"p={p_value:.3f}", file=sys.stderr)

    with open(sys.argv[2], "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    main()
