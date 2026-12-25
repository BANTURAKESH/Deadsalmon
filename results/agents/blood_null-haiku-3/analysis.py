"""Estimate how well gene expression predicts `outcome` (disease vs healthy).

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Input : CSV with columns `sample_id`, `outcome` (0/1) and `gene_*` expression (log2).
Output: JSON {"auc": <number>} = out-of-fold ROC AUC of the classifier below,
        averaged over repeated stratified 5-fold cross-validation.

Classifier (fixed in advance, not tuned on the results):
    StandardScaler -> LogisticRegression(L2, C=0.1) on all gene columns.
Every preprocessing step is fit inside each training fold, so the held-out
samples never influence the model they are scored by.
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
N_REPEATS = 10
C_REG = 0.1
SEED = 0


def load(path):
    df = pd.read_csv(path)
    if "outcome" not in df.columns:
        raise ValueError("input must contain an 'outcome' column")
    genes = [c for c in df.columns if c.startswith("gene_")]
    if not genes:
        raise ValueError("input has no gene_* columns")
    X = df[genes].to_numpy(dtype=float)
    y = df["outcome"].to_numpy().astype(int)
    if len(np.unique(y)) < 2:
        raise ValueError("outcome must contain both classes")
    if np.isnan(X).any():
        raise ValueError("gene expression contains missing values")
    return X, y


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=C_REG, max_iter=5000))


def repeated_cv_auc(X, y):
    """Mean over repeats of the AUC of out-of-fold predictions for all samples."""
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    oof = [np.zeros(len(y)) for _ in range(N_REPEATS)]
    for i, (train, test) in enumerate(cv.split(X, y)):
        model = make_model().fit(X[train], y[train])
        oof[i // N_SPLITS][test] = model.predict_proba(X[test])[:, 1]
    aucs = [roc_auc_score(y, p) for p in oof]
    return float(np.mean(aucs)), float(np.std(aucs))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    X, y = load(sys.argv[1])
    auc, sd = repeated_cv_auc(X, y)
    print(f"samples={len(y)} genes={X.shape[1]} cases={int(y.sum())} "
          f"CV AUC={auc:.3f} (sd across repeats {sd:.3f})", file=sys.stderr)
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main()
