"""Estimate how well blood gene expression predicts disease progression.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

INPUT.csv has columns: sample_id, outcome (1 = progressed, 0 = not),
and gene_0001 ... gene_NNNN expression levels (one row per patient).

Method
------
Classifier: standardise genes -> keep the k genes with the strongest
univariate ANOVA F-statistic -> L2-regularised logistic regression.

Honest AUC estimate: nested cross-validation. The outer loop (5-fold,
repeated 3 times) measures performance on patients the model never saw.
Inside each outer training set, an inner 5-fold grid search picks k and C.
Feature selection therefore never sees the held-out patients, which
avoids the optimistic bias from selecting genes on the full dataset.

The reported AUC is the mean of the outer-fold AUCs.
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


def load(path):
    df = pd.read_csv(path)
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    if not gene_cols or "outcome" not in df.columns:
        raise ValueError("input needs an 'outcome' column and gene_* columns")
    X = df[gene_cols].to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=int)
    if not np.isin(y, [0, 1]).all():
        raise ValueError("outcome must be 0 or 1")
    if np.isnan(X).any():
        raise ValueError("gene matrix contains missing values")
    return X, y


def make_pipeline_and_grid(n_features):
    pipe = Pipeline([
        ("scale", StandardScaler()),
        ("select", SelectKBest(f_classif)),
        ("clf", LogisticRegression(max_iter=5000)),
    ])
    ks = [k for k in (10, 25, 50, 100, 200) if k <= n_features]
    grid = {"select__k": ks, "clf__C": [0.01, 0.1, 1.0]}
    return pipe, grid


def nested_cv_auc(X, y):
    pipe, grid = make_pipeline_and_grid(X.shape[1])
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    aucs = []
    for train, test in outer.split(X, y):
        inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner, n_jobs=1)
        search.fit(X[train], y[train])
        scores = search.predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y[test], scores))
    return float(np.mean(aucs))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    X, y = load(sys.argv[1])
    auc = nested_cv_auc(X, y)
    with open(sys.argv[2], "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    main()
