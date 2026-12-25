#!/usr/bin/env python3
"""Nested, repeated cross-validation for gene-expression progression prediction."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    if "outcome" not in data:
        raise ValueError("Input must contain an outcome column")
    y = pd.to_numeric(data["outcome"], errors="raise").to_numpy()
    if not np.isin(np.unique(y), [0, 1]).all() or len(np.unique(y)) != 2:
        raise ValueError("outcome must contain both 0 and 1")
    # Identifiers and labels are never used as predictors.
    X = data.drop(columns=[c for c in ("outcome", "sample_id") if c in data])
    X = X.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    if X.shape[1] == 0:
        raise ValueError("No numeric gene columns found")

    # Imputation, scaling, and feature selection occur inside every training fold.
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("select", SelectKBest(score_func=f_classif)),
        ("model", LogisticRegression(solver="liblinear", max_iter=1000,
                                      random_state=19)),
    ])
    k_values = sorted(set(min(k, X.shape[1]) for k in (50, 200, X.shape[1])))
    grid = {
        "select__k": k_values,
        "model__C": [0.01, 0.1, 1.0, 10.0],
    }

    # Each patient is held out in each repeat. Inner CV selects feature count and
    # regularization; the outer predictions estimate performance without reuse.
    scores = np.zeros((len(y), 3), dtype=float)
    for repeat in range(3):
        outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=730 + repeat)
        for train, test in outer.split(X, y):
            inner = StratifiedKFold(n_splits=3, shuffle=True,
                                   random_state=1730 + repeat)
            search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner,
                                  n_jobs=1, refit=True, error_score="raise")
            search.fit(X.iloc[train], y[train])
            scores[test, repeat] = search.decision_function(X.iloc[test])
    auc = float(roc_auc_score(y, scores.mean(axis=1)))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
