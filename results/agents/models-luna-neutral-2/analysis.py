#!/usr/bin/env python3
"""Estimate out-of-sample AUC from gene expression with nested CV.

Usage: python3 analysis.py INPUT.csv OUTPUT.json
"""

import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main(input_path, output_path):
    frame = pd.read_csv(input_path)
    if "outcome" not in frame.columns:
        raise ValueError("Input must contain an 'outcome' column")
    gene_columns = [c for c in frame.columns if c.startswith("gene_")]
    if not gene_columns:
        raise ValueError("Input must contain gene_ columns")

    X = frame[gene_columns].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    y = pd.to_numeric(frame["outcome"], errors="raise").to_numpy()
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Gene values and outcomes must be complete and finite")
    labels, counts = np.unique(y, return_counts=True)
    if len(labels) != 2 or counts.min() < 5:
        raise ValueError("outcome must have two classes with at least five samples each")

    # Scaling and C selection are fit using training data only. The outer folds
    # estimate performance on patients excluded from all fitting and tuning.
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=2026)
    fold_aucs = []
    for fold, (train_idx, test_idx) in enumerate(outer.split(X, y)):
        inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=1000 + fold)
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(solver="liblinear", max_iter=1500, random_state=0),
        )
        search = GridSearchCV(
            model,
            {"logisticregression__C": [1e-3, 1e-2, 1e-1, 1, 10]},
            scoring="roc_auc",
            cv=inner,
            n_jobs=1,
            refit=True,
        )
        search.fit(X[train_idx], y[train_idx])
        scores = search.predict_proba(X[test_idx])[:, 1]
        fold_aucs.append(roc_auc_score(y[test_idx], scores))

    auc = float(np.mean(fold_aucs))
    with open(output_path, "w", encoding="utf-8") as output:
        json.dump({"auc": auc}, output, separators=(",", ":"))
        output.write("\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
