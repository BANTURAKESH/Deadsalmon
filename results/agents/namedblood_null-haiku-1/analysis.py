#!/usr/bin/env python3
"""Estimate how well gene expression predicts `outcome` on NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Method
- Samples from the same patient are highly correlated (and share an outcome),
  so random K-fold CV leaks patient identity and inflates AUC (~0.82 here).
  We use StratifiedGroupKFold on patient_id, so every patient is held out
  entirely when it is scored.
- Model: standardise -> select top-k genes by ANOVA F *inside each training
  fold* (no selection on test data) -> L2 logistic regression.
- AUC is the pooled out-of-fold AUC, averaged over 20 random fold assignments
  to reduce split-to-split noise.
- Writes {"auc": <float>} to OUTPUT.json.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

K_GENES = 20
C_REG = 0.1
N_FOLDS = 5
N_REPEATS = 20


def load(path):
    df = pd.read_csv(path)
    genes = [c for c in df.columns if c.startswith("gene_")]
    if not genes:
        raise ValueError("no gene_* columns found")
    X = df[genes].to_numpy(dtype=float)
    y = df["outcome"].to_numpy().astype(int)
    groups = df["patient_id"].astype(str).to_numpy()
    return X, y, groups


def grouped_oof_auc(X, y, groups, seed, k, n_splits):
    pipe = make_pipeline(
        StandardScaler(),
        SelectKBest(f_classif, k=k),
        LogisticRegression(C=C_REG, max_iter=5000),
    )
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for tr, te in cv.split(X, y, groups):
        model = clone(pipe).fit(X[tr], y[tr])
        oof[te] = model.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, oof)


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    in_path, out_path = sys.argv[1], sys.argv[2]
    warnings.filterwarnings("ignore")

    X, y, groups = load(in_path)
    n_patients = len(np.unique(groups))
    if len(np.unique(y)) < 2:
        raise ValueError("outcome has only one class")
    n_splits = min(N_FOLDS, n_patients)
    k = min(K_GENES, X.shape[1])

    aucs = [
        grouped_oof_auc(X, y, groups, seed, k, n_splits)
        for seed in range(N_REPEATS)
    ]

    auc = float(np.mean(aucs))
    with open(out_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main()
