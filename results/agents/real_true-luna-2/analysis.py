#!/usr/bin/env python3
"""Estimate out-of-fold AUC from numeric acoustic features.

Usage: python3 analysis.py INPUT.csv OUTPUT.json
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main(input_path: str, output_path: str) -> None:
    data = pd.read_csv(input_path)
    if "outcome" not in data.columns:
        raise ValueError("Input must contain an 'outcome' column")
    feature_columns = [c for c in data.columns if c not in ("outcome", "sample_id")]
    if not feature_columns:
        raise ValueError("Input has no feature columns")
    X = data[feature_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float, copy=True)
    X[~np.isfinite(X)] = np.nan
    y = pd.to_numeric(data["outcome"], errors="coerce").to_numpy()
    valid = np.isfinite(y)
    X, y = X[valid], y[valid].astype(int)
    if len(np.unique(y)) != 2:
        raise ValueError("Outcome must contain both binary classes (0 and 1)")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Outcome values must be 0 or 1")
    minority = int(np.bincount(y, minlength=2).min())
    folds = min(5, minority)
    if folds < 2:
        raise ValueError("At least two examples of each outcome are required")

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.03, max_iter=2000, solver="liblinear"),
    )
    cv = RepeatedStratifiedKFold(n_splits=folds, n_repeats=5, random_state=47)
    scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=1)
    # Each fold evaluates held-out recordings; averaging the fold AUCs across
    # repeated partitions gives a stable estimate without fitting on test rows.
    auc = float(np.mean(scores))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"auc": round(auc, 6)}, f)
        f.write("\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
