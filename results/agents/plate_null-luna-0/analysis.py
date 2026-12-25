#!/usr/bin/env python3
"""Estimate gene-expression discrimination with nested cross-validation."""
import argparse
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_csv")
    parser.add_argument("output_json")
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    if "outcome" not in df.columns:
        raise ValueError("Input must contain an outcome column")
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    if not gene_cols:
        raise ValueError("Input must contain gene_* columns")
    X = df[gene_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(df["outcome"], errors="raise").to_numpy()
    if len(np.unique(y)) != 2 or pd.isna(y).any():
        raise ValueError("outcome must contain exactly two non-missing classes")
    if len(y) < 40:
        raise ValueError("At least 40 patients are required for nested cross-validation")

    # Imputation, univariate feature selection, and scaling are fitted only on
    # each training fold. The inner CV chooses feature count and regularization.
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("select", SelectKBest(score_func=f_classif)),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(solver="liblinear", max_iter=2000)),
    ])
    ks = sorted(set(min(k, X.shape[1]) for k in (5, 10, 20, 50, 100, 200, 500, 1000, 2000)))
    grid = {"select__k": ks, "model__C": (0.01, 0.1, 1.0, 10.0)}
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=20261224)
    predictions = np.full((5, len(y)), np.nan)
    for split_no, (train, test) in enumerate(outer.split(X, y)):
        repeat = split_no // 5
        inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=1100 + split_no)
        search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner, n_jobs=1,
                              refit=True, error_score="raise")
        search.fit(X[train], y[train])
        predictions[repeat, test] = search.predict_proba(X[test])[:, 1]

    # Each repeat gives every patient one out-of-fold score. Average the five
    # repeat-level AUCs to avoid treating repeated predictions as new patients.
    auc = float(np.mean([roc_auc_score(y, p) for p in predictions]))
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
