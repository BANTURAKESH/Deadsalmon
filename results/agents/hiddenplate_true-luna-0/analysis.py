#!/usr/bin/env python3
"""Estimate out-of-sample gene-expression AUC with nested stratified CV."""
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


def main(input_path, output_path):
    df = pd.read_csv(input_path)
    if "outcome" not in df:
        raise ValueError("Input must contain an outcome column")
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    if not gene_cols:
        gene_cols = [c for c in df.columns if c not in ("outcome", "sample_id")]
    X = df[gene_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(df["outcome"], errors="raise").to_numpy()
    if np.isnan(y).any() or len(np.unique(y)) != 2:
        raise ValueError("outcome must contain two nonmissing classes")

    # Feature ranking, imputation, scaling, and model tuning all happen inside
    # each training fold. The outer folds provide untouched predictions.
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("select", SelectKBest(score_func=f_classif)),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(solver="liblinear",
                                      max_iter=1000, class_weight="balanced")),
    ])
    k_values = sorted(set(min(k, X.shape[1]) for k in (5, 10, 20, 50, 100, 200)))
    grid = {"select__k": k_values, "model__C": [0.01, 0.1, 1.0, 10.0]}
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=2026)
    predictions = []
    labels = []
    for train, test in outer.split(X, y):
        inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=2027)
        search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner,
                              n_jobs=1, refit=True, error_score="raise")
        search.fit(X[train], y[train])
        predictions.extend(search.predict_proba(X[test])[:, 1])
        labels.extend(y[test])
    auc = float(roc_auc_score(labels, predictions))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"auc": round(auc, 6)}, f)
        f.write("\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
