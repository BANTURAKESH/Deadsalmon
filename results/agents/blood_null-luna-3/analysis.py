#!/usr/bin/env python3
"""Estimate out-of-sample AUC for gene expression with nested CV.

Usage: python3 analysis.py INPUT.csv OUTPUT.json
"""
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
        raise ValueError("Input must contain an 'outcome' column")
    gene_cols = [c for c in data.columns if c.startswith("gene_")]
    if not gene_cols:
        raise ValueError("Input must contain gene_ columns")
    data = data.loc[data["outcome"].notna()]
    X = data[gene_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y = data["outcome"].to_numpy()
    if len(np.unique(y)) != 2:
        raise ValueError("outcome must contain exactly two classes")

    # Keep the feature count grid valid if this is rerun on a narrower panel.
    n_features = X.shape[1]
    ks = sorted(set(k for k in (10, 50, 200, 1000) if k <= n_features))
    ks.append("all")
    pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("select", SelectKBest(score_func=f_classif)),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(solver="liblinear", max_iter=1500,
                                      random_state=829)),
    ])
    params = {"select__k": ks, "model__C": [0.01, 0.1, 1, 10]}
    n_splits = min(5, int(np.bincount(pd.factorize(y)[0]).min()))
    if n_splits < 2:
        raise ValueError("Need at least two examples in each outcome class")
    outer = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=829)
    predictions = np.zeros(len(y), dtype=float)
    for fold, (train, test) in enumerate(outer.split(X, y)):
        inner_splits = min(3, int(np.bincount(pd.factorize(y[train])[0]).min()))
        inner = StratifiedKFold(n_splits=inner_splits, shuffle=True,
                                random_state=100 + fold)
        search = GridSearchCV(pipeline, params, scoring="roc_auc", cv=inner,
                              n_jobs=1, refit=True)
        search.fit(X[train], y[train])
        predictions[test] = search.predict_proba(X[test])[:, 1]
    auc = float(roc_auc_score(y, predictions))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
