"""Estimate how well gene expression predicts `outcome` on new patients.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Model: standardise all gene_* columns, then L2-regularised logistic regression
(C=1, fixed in advance, not tuned on the data). Scaling and fitting happen
inside every CV fold, so no information from held-out samples leaks into
training.

Estimate: mean held-out AUC over 10 repeats of stratified 5-fold CV.
Output JSON: {"auc": <float>}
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

C_REG = 1.0
N_SPLITS = 5
N_REPEATS = 10
SEED = 0


def load(path):
    df = pd.read_csv(path)
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    if "outcome" not in df.columns or not gene_cols:
        raise ValueError("input needs an 'outcome' column and gene_* columns")
    y = df["outcome"].astype(int).to_numpy()
    X = df[gene_cols].astype(float).to_numpy()
    if np.isnan(X).any():
        raise ValueError("gene columns contain missing values")
    if len(np.unique(y)) != 2:
        raise ValueError("outcome must contain both classes")
    return X, y


def estimate_auc(X, y):
    cv = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED
    )
    fold_aucs = []
    for train, test in cv.split(X, y):
        model = make_pipeline(
            StandardScaler(), LogisticRegression(C=C_REG, max_iter=5000)
        )
        model.fit(X[train], y[train])
        scores = model.predict_proba(X[test])[:, 1]
        fold_aucs.append(roc_auc_score(y[test], scores))
    fold_aucs = np.asarray(fold_aucs)
    return float(fold_aucs.mean()), float(fold_aucs.std(ddof=1) / np.sqrt(len(fold_aucs)))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    X, y = load(sys.argv[1])
    auc, se = estimate_auc(X, y)
    print(f"n={len(y)} genes={X.shape[1]} CV AUC={auc:.4f} (SE over folds {se:.4f})")
    with open(sys.argv[2], "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    main()
