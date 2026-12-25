#!/usr/bin/env python3
"""Leakage-safe nested-CV gene-expression classifier; usage: analysis.py INPUT.csv OUTPUT.json"""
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
    data = pd.read_csv(input_path)
    if "outcome" not in data:
        raise ValueError("Input must contain an outcome column")
    gene_columns = [c for c in data.columns if c.startswith("gene_")]
    if not gene_columns:
        raise ValueError("Input must contain gene_* columns")
    X = data[gene_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(data["outcome"], errors="raise").to_numpy()
    if len(np.unique(y)) != 2 or len(y) < 20:
        raise ValueError("At least 20 rows and two outcome classes are required")

    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("select", SelectKBest(score_func=f_classif)),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(solver="liblinear", max_iter=1000, class_weight="balanced")),
    ])
    # Each choice of feature count and regularization is made using only the
    # outer training set. The outer folds then estimate performance on unseen rows.
    counts = sorted(set(min(k, len(gene_columns)) for k in (5, 10, 20, 40, 80, 160, 320, 640, len(gene_columns))))
    grid = {"select__k": counts, "model__C": (0.01, 0.1, 1.0, 10.0)}
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
    predictions = np.full(len(y), np.nan)
    for train, test in outer.split(X, y):
        inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=2027)
        search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner, n_jobs=1, refit=True)
        search.fit(X[train], y[train])
        predictions[test] = search.predict_proba(X[test])[:, 1]
    auc = float(roc_auc_score(y, predictions))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
