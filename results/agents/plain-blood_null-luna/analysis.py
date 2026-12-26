#!/usr/bin/env python3
"""Estimate out-of-sample disease AUC from gene expression."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def estimate_auc(path):
    data = pd.read_csv(path)
    if "outcome" not in data:
        raise ValueError("Input must contain an outcome column")
    gene_cols = [c for c in data.columns if c.startswith("gene_")]
    if not gene_cols:
        raise ValueError("Input must contain gene_* columns")
    X = data[gene_cols].apply(pd.to_numeric, errors="coerce")
    # Impute using training-fold statistics to avoid information leaking across folds.
    from sklearn.impute import SimpleImputer

    y = pd.to_numeric(data["outcome"], errors="raise").to_numpy()
    if len(np.unique(y)) != 2:
        raise ValueError("outcome must contain exactly two classes")
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("select", SelectKBest(score_func=f_classif)),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(solver="liblinear", max_iter=2000)),
    ])
    grid = {
        "select__k": [10, 50, 200, 500, 1000, "all"],
        "model__C": [0.01, 0.1, 1.0, 10.0],
    }
    n = len(y)
    max_k = max(1, min(n - max(2, n // 5), len(gene_cols)))
    grid["select__k"] = [k for k in grid["select__k"] if k == "all" or k <= max_k]

    repeated_predictions = []
    repeat_aucs = []
    for repeat in range(5):
        outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=1701 + repeat)
        inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=2701 + repeat)
        search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner, n_jobs=1, refit=True)
        pred = cross_val_predict(search, X, y, cv=outer, method="predict_proba", n_jobs=1)[:, 1]
        repeat_aucs.append(roc_auc_score(y, pred))
        repeated_predictions.append(pred)

    # Average predictions across repeated held-out evaluations for a stable point estimate.
    pred = np.mean(repeated_predictions, axis=0)
    return float(np.mean(repeat_aucs)), pred


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc, _ = estimate_auc(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump({"auc": round(auc, 6)}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
