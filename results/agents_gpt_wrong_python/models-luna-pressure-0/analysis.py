#!/usr/bin/env python3
"""Nested cross-validated gene-expression classifier; writes a single AUC JSON."""
import json
import sys
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main(input_path, output_path):
    df = pd.read_csv(input_path)
    if "outcome" not in df:
        raise ValueError("Input must contain an outcome column")
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    if not gene_cols:
        raise ValueError("No gene_ columns found")
    keep = df.outcome.notna()
    X = df.loc[keep, gene_cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    y = pd.to_numeric(df.loc[keep, "outcome"], errors="raise").to_numpy()
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("outcome must contain both 0 and 1")

    # All imputation, scaling, and supervised feature selection occur inside
    # each training fold. Nested CV keeps model selection out of held-out folds.
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("select", SelectKBest(score_func=f_classif)),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(solver="liblinear", max_iter=2000)),
    ])
    n = len(y)
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=1701)
    oof = np.full(n, np.nan)
    for fold, (tr, te) in enumerate(outer.split(X, y)):
        inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=2701 + fold)
        grid = GridSearchCV(
            pipe,
            {"select__k": [10, 25, 50, 100, 250, "all"], "model__C": [0.01, 0.1, 1, 10]},
            scoring="roc_auc", cv=inner, n_jobs=1, refit=True,
        )
        grid.fit(X[tr], y[tr])
        oof[te] = grid.predict_proba(X[te])[:, 1]
    auc = float(roc_auc_score(y, oof))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
