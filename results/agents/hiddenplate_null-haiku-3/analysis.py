"""Estimate how well blood gene expression predicts disease progression.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

INPUT.csv must contain an `outcome` column (1 = progressed, 0 = did not) and
gene expression columns named `gene_*`. Other columns (e.g. `sample_id`) are ignored.

Method
------
A classifier is built as a pipeline: standardise genes -> keep the k genes with
the highest ANOVA F-score against the outcome -> L2 logistic regression.
Because only ~160 patients are available and there are ~2000 genes, the number
of genes k and the regularisation strength C are tuned by an inner
cross-validation. The reported AUC comes from an OUTER cross-validation that
never sees the test fold during tuning or gene selection (nested CV). That gives
an honest estimate of performance on new patients rather than an optimistic
score from tuning on the same folds.

The result written is the mean outer-fold ROC AUC, averaged over repeated
stratified splits for stability.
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

warnings.filterwarnings("ignore")

SEED = 0
OUTER_SPLITS = 5
OUTER_REPEATS = 4
INNER_SPLITS = 5
K_GRID = [10, 25, 50, 100, 200]
C_GRID = [0.01, 0.1, 1.0]


def load(path):
    df = pd.read_csv(path)
    if "outcome" not in df.columns:
        raise SystemExit("input has no 'outcome' column")
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    if not gene_cols:
        raise SystemExit("input has no gene_* columns")
    X = df[gene_cols].apply(pd.to_numeric, errors="coerce")
    keep = X.notna().all(axis=1)
    if not keep.all():
        X = X[keep]
    y = df.loc[X.index, "outcome"].astype(int).to_numpy()
    if len(np.unique(y)) < 2:
        raise SystemExit("outcome has only one class")
    return X.to_numpy(dtype=float), y


def make_model(n_genes):
    k_max = min(max(K_GRID), n_genes)
    pipe = Pipeline([
        ("scale", StandardScaler()),
        ("select", SelectKBest(f_classif, k=min(K_GRID[0], n_genes))),
        ("clf", LogisticRegression(max_iter=5000)),
    ])
    grid = {
        "select__k": [k for k in K_GRID if k <= k_max],
        "clf__C": C_GRID,
    }
    inner = StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=SEED)
    return GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner, n_jobs=1, refit=True)


def nested_auc(X, y):
    outer = RepeatedStratifiedKFold(
        n_splits=OUTER_SPLITS, n_repeats=OUTER_REPEATS, random_state=SEED
    )
    fold_aucs = []
    for train, test in outer.split(X, y):
        model = make_model(X.shape[1])
        model.fit(X[train], y[train])
        scores = model.predict_proba(X[test])[:, 1]
        fold_aucs.append(roc_auc_score(y[test], scores))
    return float(np.mean(fold_aucs)), float(np.std(fold_aucs)), len(fold_aucs)


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    X, y = load(sys.argv[1])
    auc, sd, n_folds = nested_auc(X, y)
    with open(sys.argv[2], "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)
    print(f"n={len(y)} genes={X.shape[1]} outer_folds={n_folds} "
          f"nested_cv_auc={auc:.4f} fold_sd={sd:.4f}", file=sys.stderr)


if __name__ == "__main__":
    main()
