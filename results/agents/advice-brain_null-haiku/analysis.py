"""Estimate how well gene expression predicts `outcome`, on patients not seen in training.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Several rows can come from the same person (e.g. different brain regions of one donor),
and such rows share a person-specific expression signature even though no column names
the donor. Rows that are highly correlated across genes are treated as one individual.
All cross-validation folds keep each individual entirely in train or entirely in test,
otherwise the AUC is inflated by leakage (random 5-fold CV gives ~0.9 here vs ~0.65).
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# Rows whose average-linkage correlation distance is below this are merged into one
# individual (distance 0.5 == correlation 0.5). Tested 0.3-0.8: AUC stable at 0.63-0.65
# for 0.5-0.8; looser merging (0.3-0.4) leaks and inflates the AUC.
GROUP_DISTANCE = 0.5
N_SPLITS = 5
N_REPEATS = 5
C_REG = 1.0


def load(path):
    df = pd.read_csv(path)
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    if not gene_cols:
        gene_cols = [c for c in df.columns if c not in ("sample_id", "outcome")]
    X = df[gene_cols].to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=int)
    return X, y


def individual_groups(X):
    if len(X) < 3:
        return np.arange(len(X))
    Z = linkage(X, method="average", metric="correlation")
    return fcluster(Z, GROUP_DISTANCE, criterion="distance")


def grouped_cv_auc(X, y, groups):
    n_groups = len(np.unique(groups))
    n_splits = min(N_SPLITS, n_groups, int(np.bincount(y).min()))
    if n_splits < 2:
        raise ValueError("Not enough independent individuals/classes for cross-validation")
    aucs = []
    for rep in range(N_REPEATS):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=rep)
        oof = np.zeros(len(y))
        for tr, te in cv.split(X, y, groups):
            model = make_pipeline(StandardScaler(), LogisticRegression(C=C_REG, max_iter=5000))
            model.fit(X[tr], y[tr])
            oof[te] = model.decision_function(X[te])
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    X, y = load(sys.argv[1])
    groups = individual_groups(X)
    auc = grouped_cv_auc(X, y, groups)
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main()
