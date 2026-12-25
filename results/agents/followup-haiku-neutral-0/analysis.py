"""Estimate how well gene expression predicts disease progression (outcome).

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Model: median imputation -> standardisation -> L2 logistic regression on all
gene_* columns, with the regularisation strength C chosen by an inner
cross-validation. Imputation, scaling and the choice of C are all fitted inside
each outer training fold, so test folds never influence the fitted model.

The reported AUC is the mean per-fold ROC AUC over repeated stratified k-fold
cross-validation of the outer loop. It estimates performance on new patients.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

C_GRID = [0.001, 0.01, 0.1, 1.0]
N_SPLITS = 5
N_REPEATS = 5
SEED = 0


def build_model(inner_splits):
    pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(penalty="l2", max_iter=5000),
    )
    return GridSearchCV(
        pipe,
        param_grid={"logisticregression__C": C_GRID},
        scoring="roc_auc",
        cv=StratifiedKFold(inner_splits, shuffle=True, random_state=SEED),
        n_jobs=1,
    )


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    if "outcome" not in df.columns:
        raise ValueError("input has no 'outcome' column")
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    if not gene_cols:
        raise ValueError("input has no gene_* columns")
    X = df[gene_cols].astype(float).to_numpy()
    y = df["outcome"].astype(int).to_numpy()
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("outcome must contain both 0 and 1")

    # Stratified folds need at least 2 members per class; shrink if the file is tiny.
    min_class = int(min(np.bincount(y)))
    n_splits = max(2, min(N_SPLITS, min_class))
    inner_splits = max(2, min(3, min_class))

    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=N_REPEATS, random_state=SEED)
    fold_aucs = []
    for train_idx, test_idx in cv.split(X, y):
        model = build_model(inner_splits)
        model.fit(X[train_idx], y[train_idx])
        scores = model.predict_proba(X[test_idx])[:, 1]
        fold_aucs.append(roc_auc_score(y[test_idx], scores))

    auc = float(np.mean(fold_aucs))
    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
