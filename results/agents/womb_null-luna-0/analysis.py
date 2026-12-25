#!/usr/bin/env python3
"""Estimate gene expression discrimination with nested cross validation.

Usage: python3 analysis.py INPUT.csv OUTPUT.json
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def estimate_auc(path):
    data = pd.read_csv(path)
    if "outcome" not in data.columns:
        raise ValueError("Input must contain an 'outcome' column")
    genes = [c for c in data.columns if c.startswith("gene_")]
    if not genes:
        raise ValueError("Input must contain gene_ columns")
    x = data[genes].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(data["outcome"], errors="coerce").to_numpy()
    keep = np.isfinite(y)
    x, y = x[keep], y[keep].astype(int)
    classes = np.unique(y)
    if len(classes) != 2 or len(y) < 30:
        raise ValueError("Need at least 30 labeled rows and two outcome classes")
    # Use only genes: identifiers and labels never enter the predictor.
    pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(solver="liblinear", max_iter=2000,
                                      class_weight="balanced", random_state=17)),
    ])
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=17)
    inner = RepeatedStratifiedKFold(n_splits=3, n_repeats=1, random_state=29)
    aucs = []
    for train, test in outer.split(x, y):
        search = GridSearchCV(
            pipeline,
            {"model__C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]},
            scoring="roc_auc", cv=inner, n_jobs=1, refit=True,
        )
        search.fit(x[train], y[train])
        aucs.append(roc_auc_score(y[test], search.predict_proba(x[test])[:, 1]))
    return float(np.mean(aucs))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate_auc(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as out:
        json.dump({"auc": auc}, out)
        out.write("\n")


if __name__ == "__main__":
    main()
