#!/usr/bin/env python3
"""Estimate gene-expression classification AUC with nested cross-validation."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def estimate_auc(path):
    data = pd.read_csv(path)
    if "outcome" not in data:
        raise ValueError("Input must contain an outcome column")
    genes = [name for name in data.columns if name.startswith("gene_")]
    if not genes:
        raise ValueError("No gene_* columns found")
    X = data[genes].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(data["outcome"], errors="raise").to_numpy()
    if len(np.unique(y)) != 2 or pd.isna(X).all(axis=None):
        raise ValueError("Need two outcome classes and observed gene values")

    # Feature ranking, scaling, and tuning are all refit within each training fold.
    model = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("select", SelectKBest(score_func=f_classif)),
        ("scale", StandardScaler()),
        ("lr", LogisticRegression(solver="liblinear", max_iter=1500)),
    ])
    grid = {
        "select__k": [20, 60, 150, "all"],
        "lr__C": [0.03, 0.3, 3.0],
    }
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=31415)
    predictions = np.full((2, len(y)), np.nan)
    for fold, (train, test) in enumerate(outer.split(X, y)):
        inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=2000 + fold)
        search = GridSearchCV(model, grid, scoring="roc_auc", cv=inner,
                              n_jobs=1, refit=True, error_score="raise")
        search.fit(X.iloc[train], y[train])
        predictions[fold // 5, test] = search.predict_proba(X.iloc[test])[:, 1]
    scores = [roc_auc_score(y, row) for row in predictions]
    return float(np.mean(scores))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate_auc(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as output:
        json.dump({"auc": auc}, output)
        output.write("\n")


if __name__ == "__main__":
    main()
