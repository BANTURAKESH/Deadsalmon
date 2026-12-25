#!/usr/bin/env python3
"""Nested cross-validated gene-expression classifier; writes an AUC JSON file."""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score


def estimate_auc(frame):
    if "outcome" not in frame:
        raise ValueError("input must contain an outcome column")
    genes = [c for c in frame.columns if c.startswith("gene_")]
    if not genes:
        raise ValueError("input must contain gene_ columns")
    X = frame[genes].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(frame["outcome"], errors="coerce").to_numpy()
    keep = np.isfinite(y)
    X, y = X[keep], y[keep].astype(int)
    if len(np.unique(y)) != 2:
        raise ValueError("outcome must contain both classes")
    # Repeated out-of-fold predictions reduce dependence on a single split.
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=2026)
    inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=710)
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("select", SelectKBest(score_func=f_classif)),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(solver="liblinear", max_iter=2000, class_weight="balanced")),
    ])
    grid = {"select__k": [10, 25, 50, 100, 250], "model__C": [0.01, 0.1, 1, 10]}
    # cross_val_predict requires one prediction per row. Repeated CV is instead
    # scored foldwise and averaged, preserving each held-out evaluation.
    scores = []
    for train, test in outer.split(X, y):
        search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner, n_jobs=1, refit=True)
        search.fit(X[train], y[train])
        scores.append(roc_auc_score(y[test], search.predict_proba(X[test])[:, 1]))
    return float(np.mean(scores))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_csv")
    parser.add_argument("output_json")
    args = parser.parse_args()
    auc = estimate_auc(pd.read_csv(args.input_csv))
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump({"auc": round(auc, 6)}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
