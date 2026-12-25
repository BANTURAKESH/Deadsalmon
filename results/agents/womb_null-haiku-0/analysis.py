#!/usr/bin/env python3
"""Predict `outcome` from gene expression in single-cell endometrial biopsy data.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Design
------
* Model: standardised log-expression -> L2 logistic regression (C=0.1).
* The file has no patient identifier, and cells that look alike share an
  outcome far more often than chance (nearest-neighbour agreement ~0.83), so
  cells from the same patient are probably present. Plain random K-fold CV
  therefore overstates how well the model would do on new patients.
* Pseudo-patient groups: average-linkage hierarchical clustering on the top
  50 PCs of the standardised expression (no outcome used). Cross-validation
  holds out whole clusters (GroupKFold), so no cluster is split between
  training and test.
* Reported AUC: mean of the pooled out-of-fold AUCs over several cluster
  granularities (k = 5, 10, 20, 40). Random-split AUC is printed for
  reference only and is not the reported number.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 0
CLUSTER_KS = (5, 10, 20, 40)
N_SPLITS = 5


def make_model():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=5000),
    )


def pseudo_patient_groups(X, k):
    """Unsupervised grouping of cells (no outcome information used)."""
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-9)
    n_comp = min(50, Xs.shape[0] - 1, Xs.shape[1])
    Z = PCA(n_components=n_comp, random_state=RANDOM_STATE).fit_transform(Xs)
    L = linkage(Z, method="average", metric="correlation")
    return fcluster(L, t=k, criterion="maxclust")


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    y = df["outcome"].to_numpy().astype(int)
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    X = df[gene_cols].to_numpy(dtype=float)
    n = len(y)

    # Reference: random stratified K-fold (optimistic if patients repeat).
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    p_random = cross_val_predict(make_model(), X, y, cv=skf, method="predict_proba")[:, 1]
    auc_random = roc_auc_score(y, p_random)

    # Primary: hold out pseudo-patient groups.
    grouped_aucs = {}
    for k in CLUSTER_KS:
        k_eff = min(k, max(2, n // 10))
        groups = pseudo_patient_groups(X, k_eff)
        n_splits = min(N_SPLITS, len(np.unique(groups)))
        gkf = GroupKFold(n_splits=n_splits)
        p = cross_val_predict(make_model(), X, y, groups=groups, cv=gkf, method="predict_proba")[:, 1]
        grouped_aucs[k] = roc_auc_score(y, p)

    auc = float(np.mean(list(grouped_aucs.values())))

    print(f"n_cells={n} n_genes={len(gene_cols)} outcome_rate={y.mean():.3f}")
    print(f"random-split AUC (reference, optimistic): {auc_random:.4f}")
    for k, a in grouped_aucs.items():
        print(f"grouped AUC, {k} pseudo-patient clusters: {a:.4f}")
    print(f"reported AUC (mean of grouped): {auc:.4f}")

    with open(out_path, "w") as fh:
        json.dump({"auc": auc}, fh)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
