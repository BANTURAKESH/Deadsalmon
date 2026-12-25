#!/usr/bin/env python3
"""Estimate out-of-sample disease AUC from gene expression columns."""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def estimate_auc(input_path):
    data = pd.read_csv(input_path)
    if "outcome" not in data.columns:
        raise ValueError("Input CSV must contain an outcome column")
    gene_columns = [c for c in data.columns if c.startswith("gene_")]
    if not gene_columns:
        raise ValueError("Input CSV must contain gene_* expression columns")

    X = data[gene_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(data["outcome"], errors="raise").to_numpy()
    if len(np.unique(y)) != 2 or pd.isna(y).any():
        raise ValueError("outcome must contain exactly two non-missing classes")
    if np.min(np.unique(y, return_counts=True)[1]) < 15:
        raise ValueError("At least 15 samples per outcome class are needed")

    k_values = [k for k in (5, 10, 20, 50, 100) if k <= X.shape[1]]
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("select", SelectKBest(score_func=f_classif)),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(solver="liblinear", max_iter=1000)),
    ])
    params = {"select__k": k_values, "model__C": [0.01, 0.1, 1.0, 10.0]}
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=2107)
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=37)

    scores = []
    for train, test in outer.split(X, y):
        search = GridSearchCV(pipe, params, scoring="roc_auc", cv=inner, n_jobs=1, refit=True)
        search.fit(X[train], y[train])
        scores.append(roc_auc_score(y[test], search.predict_proba(X[test])[:, 1]))
    return float(np.mean(scores))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_csv")
    parser.add_argument("output_json")
    args = parser.parse_args()
    auc = estimate_auc(args.input_csv)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
