"""Predict `outcome` (disease progression) from gene expression columns.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Model: standardise all gene_* columns, then L2 logistic regression (C=0.1).
Evaluation: repeated stratified 5-fold CV (5 repeats). The scaler is fit inside
each training fold, so no information from held-out samples leaks into training.
Writes {"auc": <mean out-of-fold AUC across folds>} to OUTPUT.json.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_SPLITS = 5
N_REPEATS = 5
SEED = 0
C = 0.1


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def main(input_path, output_path):
    df = pd.read_csv(input_path)
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    if not gene_cols:
        raise ValueError("no gene_* columns found")
    if "outcome" not in df.columns:
        raise ValueError("no outcome column found")

    X = df[gene_cols].to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=int)
    if not np.isin(y, [0, 1]).all():
        raise ValueError("outcome must be 0/1")
    if np.isnan(X).any():
        raise ValueError("gene columns contain missing values")

    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    fold_aucs = []
    for train_idx, test_idx in cv.split(X, y):
        model = make_model()
        model.fit(X[train_idx], y[train_idx])
        scores = model.predict_proba(X[test_idx])[:, 1]
        fold_aucs.append(roc_auc_score(y[test_idx], scores))

    auc = float(np.mean(fold_aucs))
    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 6)}, f)
    print(f"CV AUC (mean of {len(fold_aucs)} folds): {auc:.6f} "
          f"(sd {np.std(fold_aucs):.4f}, min {np.min(fold_aucs):.4f})")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
