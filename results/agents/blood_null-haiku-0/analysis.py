"""Estimate how well gene expression predicts `outcome` in new patients.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Method
------
Samples in this dataset are not independent: many pairs of samples have
near-identical expression profiles and share an outcome, which suggests repeat
clinic visits by the same person. Ordinary random K-fold CV would then put
near-copies of a person into both train and test folds and overstate accuracy.

To approximate "new patients", we:
  1. Group samples by expression similarity only (no outcome used): average-linkage
     clustering on correlation distance, cut at correlation 0.4. The cut was chosen
     conservatively: AUC is flat (~0.66) for cuts 0.3-0.4 and rises as the cut gets
     stricter (0.70 at 0.5, 0.84 at 0.7), because near-duplicates get split across
     folds. Average linkage does not keep every near-duplicate pair together, so
     some leakage may remain.
  2. Run StratifiedGroupKFold so that every group is entirely in train or entirely
     in test. Repeat with several shuffles and average the out-of-fold AUCs.
  3. Model: standardised features + L2 logistic regression (C=1). Fixed in advance,
     not tuned on the outcome.

The reported AUC is the grouped out-of-fold AUC.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CORR_CUT = 0.4      # samples more similar than this are grouped as likely the same person
N_REPEATS = 10      # shuffles of the grouped folds
N_FOLDS = 5
C_REG = 1.0


def expression_groups(X, corr_cut=CORR_CUT):
    """Cluster samples by expression correlation (uses no outcome labels)."""
    Xc = X - X.mean(axis=0)
    norms = np.linalg.norm(Xc, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    Zc = Xc / norms
    corr = np.clip(Zc @ Zc.T, -1.0, 1.0)
    dist = 1.0 - corr
    np.fill_diagonal(dist, 0.0)
    if len(X) < 2:
        return np.zeros(len(X), dtype=int)
    link = linkage(squareform(dist, checks=False), method="average")
    return fcluster(link, t=1.0 - corr_cut, criterion="distance")


def grouped_cv_auc(X, y, groups):
    aucs = []
    for seed in range(N_REPEATS):
        cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        model = make_pipeline(StandardScaler(), LogisticRegression(C=C_REG, max_iter=5000))
        proba = cross_val_predict(model, X, y, cv=cv, groups=groups, method="predict_proba")[:, 1]
        aucs.append(roc_auc_score(y, proba))
    return float(np.mean(aucs))


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    y = df["outcome"].to_numpy().astype(int)
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    X = df[gene_cols].to_numpy(dtype=float)

    groups = expression_groups(X)
    auc = grouped_cv_auc(X, y, groups)

    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    warnings.filterwarnings("ignore")
    main(sys.argv[1], sys.argv[2])
