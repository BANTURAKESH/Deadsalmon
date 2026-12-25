#!/usr/bin/env python3
"""Predict `outcome` (disease progression) from gene expression columns.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Method
------
Nested cross-validation, so feature selection never sees held-out patients:
  * outer loop: repeated stratified 5-fold CV (honest estimate of AUC on new patients)
  * inner step (fit on training folds only): standardise genes, keep the k genes
    with the largest absolute two-sample t-statistic, fit L2 logistic regression.
The reported AUC is the pooled out-of-fold AUC averaged over repeats.
A label-permutation test (same pipeline, shuffled outcome) gives a null AUC
distribution and a p-value, which is written alongside the AUC for context.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_REPEATS = 5
N_FOLDS = 5
TOP_K = 50          # genes kept per fold
C_REG = 0.1         # L2 strength for logistic regression
N_PERMUTATIONS = 100
SEED = 0


class TopKTTest:
    """Select the k features with the largest |t| on the training data only."""

    def __init__(self, k=TOP_K):
        self.k = k

    def fit(self, X, y):
        t, _ = stats.ttest_ind(X[y == 1], X[y == 0], axis=0)
        t = np.nan_to_num(np.abs(t))
        self.idx_ = np.argsort(-t)[: self.k]
        return self

    def transform(self, X):
        return X[:, self.idx_]


def make_model():
    return make_pipeline(
        StandardScaler(),
        TopKTTest(TOP_K),
        LogisticRegression(C=C_REG, max_iter=1000),
    )


def cv_auc(X, y, n_repeats, seed):
    """Mean over repeats of the out-of-fold AUC (each repeat pools its folds)."""
    aucs = []
    rskf = RepeatedStratifiedKFold(
        n_splits=N_FOLDS, n_repeats=n_repeats, random_state=seed
    )
    splits = list(rskf.split(X, y))
    for r in range(n_repeats):
        oof = np.zeros(len(y))
        for tr, te in splits[r * N_FOLDS:(r + 1) * N_FOLDS]:
            model = make_model().fit(X[tr], y[tr])
            oof[te] = model.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs)), float(np.std(aucs))


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    genes = [c for c in df.columns if c.startswith("gene_")]
    X = df[genes].to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=int)

    auc, auc_sd = cv_auc(X, y, N_REPEATS, SEED)

    # Permutation null: same pipeline with shuffled labels.
    rng = np.random.default_rng(SEED)
    null = []
    for _ in range(N_PERMUTATIONS):
        yp = rng.permutation(y)
        null.append(cv_auc(X, yp, 1, SEED)[0])
    null = np.asarray(null)
    p_value = float((np.sum(null >= auc) + 1) / (len(null) + 1))

    with open(out_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)

    # Diagnostics go to stdout only.
    diagnostics = {
        "auc": round(auc, 4),
        "auc_sd_across_repeats": round(auc_sd, 4),
        "null_auc_mean": round(float(null.mean()), 4),
        "null_auc_95th": round(float(np.quantile(null, 0.95)), 4),
        "permutation_p_value": round(p_value, 4),
        "n_samples": int(len(y)),
        "n_genes": int(len(genes)),
    }
    print(json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
