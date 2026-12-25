#!/usr/bin/env python3
"""Estimate how well gene expression predicts `outcome` in new patients.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Model: median imputation, standardisation and L2-regularised logistic
regression on all gene_* columns (no feature selection).

Estimate: repeated stratified k-fold cross-validation; the reported AUC is the
mean of the per-fold ROC AUCs. Imputation and scaling are fitted inside each
training fold, so no test-fold information leaks into the model.

Check: the same CV is re-run with the outcome labels randomly permuted. If the
real AUC does not beat the permuted-label AUCs, the signal is not convincing.

Only {"auc": <number>} is written to OUTPUT.json; diagnostics go to stdout.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

C_REG = 0.01      # inverse L2 strength; AUC was flat across 0.001-0.1 in exploration
N_SPLITS = 5
N_REPEATS = 5
N_PERMUTATIONS = 10
SEED = 1


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=C_REG, max_iter=5000),
    )


def cv_fold_aucs(X, y, seed):
    """Per-fold ROC AUCs from repeated stratified k-fold CV."""
    n_splits = min(N_SPLITS, int(np.bincount(y).min()))
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=N_REPEATS, random_state=seed)
    aucs = []
    for train, test in cv.split(X, y):
        model = make_model().fit(X[train], y[train])
        scores = model.predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y[test], scores))
    return np.array(aucs)


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    in_path, out_path = sys.argv[1], sys.argv[2]

    df = pd.read_csv(in_path)
    if "outcome" not in df.columns:
        sys.exit("input has no 'outcome' column")
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    if not gene_cols:
        sys.exit("input has no gene_* columns")

    df = df.dropna(subset=["outcome"])
    y = df["outcome"].astype(int).to_numpy()
    if not set(np.unique(y)) <= {0, 1}:
        sys.exit("outcome must be 0 or 1")
    if np.bincount(y, minlength=2).min() < 2:
        sys.exit("need at least 2 samples in each outcome class")
    X = df[gene_cols].to_numpy(dtype=float)
    print(f"samples={len(y)} genes={X.shape[1]} progressed={int(y.sum())} "
          f"not_progressed={int((1 - y).sum())}")

    real = cv_fold_aucs(X, y, SEED)
    auc = float(real.mean())
    print(f"CV AUC mean={auc:.4f} sd={real.std():.4f} min_fold={real.min():.4f} "
          f"folds={len(real)}")

    rng = np.random.default_rng(SEED)
    perm_means = []
    for i in range(N_PERMUTATIONS):
        perm_means.append(cv_fold_aucs(X, rng.permutation(y), SEED + 1 + i).mean())
    perm_means = np.array(perm_means)
    print(f"permuted-label CV AUC mean={perm_means.mean():.4f} "
          f"max={perm_means.max():.4f} (n={N_PERMUTATIONS})")

    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
