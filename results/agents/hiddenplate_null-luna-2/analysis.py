#!/usr/bin/env python3
"""Nested, repeated cross-validation estimate for gene-expression prediction."""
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
    genes = [c for c in data.columns if c.startswith("gene_")]
    if not genes:
        raise ValueError("No gene_ columns found")
    X = data[genes].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(data["outcome"], errors="raise").to_numpy()
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("outcome must contain both 0 and 1")

    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("select", SelectKBest(score_func=f_classif)),
        ("model", LogisticRegression(solver="liblinear", max_iter=1000)),
    ])
    k_values = sorted(set(min(k, len(genes)) for k in (25, 100, 500, len(genes))))
    grid = {"select__k": k_values, "model__C": [0.03, 0.3, 3.0]}
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=2026)
    scores = []
    for train, test in outer.split(X, y):
        inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=2027)
        search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner, n_jobs=1, refit=True)
        search.fit(X.iloc[train], y[train])
        pred = search.predict_proba(X.iloc[test])[:, 1]
        scores.append(roc_auc_score(y[test], pred))
    return float(np.mean(scores))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    result = {"auc": estimate_auc(sys.argv[1])}
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
