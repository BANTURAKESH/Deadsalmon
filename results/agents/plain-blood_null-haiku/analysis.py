"""Estimate how well gene expression predicts `outcome` on new patients.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Model: standardise all gene_* columns, then L2-regularised logistic regression
(C=1). No gene selection, so there is no selection step to leak information.

Estimate: repeated stratified 5-fold cross-validation (10 repeats). Each fold
refits the whole pipeline on training rows only and scores the held-out rows.
The reported number is the mean held-out ROC AUC over all 50 folds.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

C_REG = 1.0
N_SPLITS = 5
N_REPEATS = 10
SEED = 0


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    if "outcome" not in df.columns:
        raise SystemExit("input has no 'outcome' column")
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    if not gene_cols:
        raise SystemExit("input has no gene_* columns")

    X = df[gene_cols].to_numpy(dtype=float)
    y = df["outcome"].to_numpy().astype(int)
    if len(np.unique(y)) < 2:
        raise SystemExit("outcome has only one class; AUC is undefined")

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=C_REG, max_iter=10000),
    )
    cv = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED
    )

    fold_aucs = []
    for train_idx, test_idx in cv.split(X, y):
        model.fit(X[train_idx], y[train_idx])
        scores = model.predict_proba(X[test_idx])[:, 1]
        fold_aucs.append(roc_auc_score(y[test_idx], scores))

    auc = float(np.mean(fold_aucs))
    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
