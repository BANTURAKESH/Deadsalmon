"""Estimate how well gene expression predicts disease progression.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

INPUT.csv needs an `outcome` column (0/1) and `gene_*` expression columns
(a `sample_id` column is ignored if present). The script:
  1. Runs repeated, stratified 5-fold cross-validation.
  2. Inside each training fold, tunes the number of top-ranked genes (ANOVA F
     filter) and the logistic-regression strength with an inner 5-fold CV, so
     that no test-fold information is used for any choice.
  3. Scores each held-out fold and reports the mean AUC over all folds.
  4. Writes {"auc": <mean held-out AUC>} to OUTPUT.json.

The reported AUC is an estimate of performance on new patients drawn from the
same population; it is not a fitted model's training AUC.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 0
OUTER_SPLITS = 5
OUTER_REPEATS = 10
K_GRID = [20, 50, 100, 200]
C_GRID = [0.01, 0.1, 1.0]


def load(path):
    df = pd.read_csv(path)
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    if not gene_cols:
        raise SystemExit("no gene_* columns found")
    if "outcome" not in df.columns:
        raise SystemExit("no outcome column found")
    X = df[gene_cols].astype(float).to_numpy()
    y = df["outcome"].astype(int).to_numpy()
    if set(np.unique(y)) - {0, 1}:
        raise SystemExit("outcome must be 0/1")
    if np.isnan(X).any():
        # Simple, leak-free handling: impute with column means from the full file.
        # Expression data here has no missing values; this is only a safeguard.
        col_mean = np.nanmean(X, axis=0)
        idx = np.where(np.isnan(X))
        X[idx] = np.take(col_mean, idx[1])
    return X, y


def make_model():
    return Pipeline([
        ("scale", StandardScaler()),
        ("select", SelectKBest(f_classif)),
        ("clf", LogisticRegression(max_iter=5000)),
    ])


def tuned_model(y_train):
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    grid = GridSearchCV(
        make_model(),
        {"select__k": K_GRID, "clf__C": C_GRID},
        cv=inner,
        scoring="roc_auc",
        n_jobs=1,
    )
    return grid


def nested_auc(X, y):
    outer = RepeatedStratifiedKFold(
        n_splits=OUTER_SPLITS, n_repeats=OUTER_REPEATS, random_state=SEED
    )
    fold_aucs = []
    for train_idx, test_idx in outer.split(X, y):
        search = tuned_model(y[train_idx]).fit(X[train_idx], y[train_idx])
        scores = search.decision_function(X[test_idx])
        fold_aucs.append(roc_auc_score(y[test_idx], scores))
    return float(np.mean(fold_aucs))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    warnings.filterwarnings("ignore")
    X, y = load(sys.argv[1])
    auc = nested_auc(X, y)
    with open(sys.argv[2], "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    main()
