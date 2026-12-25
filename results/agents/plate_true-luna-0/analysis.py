#!/usr/bin/env python3
"""Estimate out-of-sample gene-expression AUC with repeated nested CV."""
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
        raise ValueError("Input must contain gene_* columns")
    data = df.loc[df.outcome.notna()]
    X = data[gene_cols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    y = data.outcome.to_numpy()
    if len(np.unique(y)) != 2:
        raise ValueError("outcome must have two classes")

    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("select", SelectKBest(score_func=f_classif)),
        ("model", LogisticRegression(solver="liblinear", max_iter=500, class_weight=None)),
    ])
    # Feature selection, scaling and tuning are refit entirely within each fold.
    k_values = sorted(set(min(k, X.shape[1]) for k in (10, 25, 50, 100, 250, 500, 1000, X.shape[1])))
    params = {"select__k": k_values, "model__C": (0.01, 0.1, 1.0, 10.0)}
    scores = []
    repeats = 3
    for seed in range(repeats):
        outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=2025 + seed)
        pred = np.full(len(y), np.nan)
        for train, test in outer.split(X, y):
            inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=904 + seed)
            search = GridSearchCV(pipe, params, scoring="roc_auc", cv=inner, n_jobs=1, refit=True)
            search.fit(X[train], y[train])
            pred[test] = search.predict_proba(X[test])[:, 1]
        scores.append(roc_auc_score(y, pred))
    auc = float(np.mean(scores))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
