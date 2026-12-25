#!/usr/bin/env python3
"""Estimate out-of-sample ROC AUC for ECG outcome prediction.

Usage: python3 analysis.py INPUT.csv OUTPUT.json
"""

import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline


def estimate_auc(input_path):
    data = pd.read_csv(input_path)
    if "outcome" not in data.columns:
        raise ValueError("Input must contain an 'outcome' column")
    y = data["outcome"]
    if y.isna().any() or y.nunique() != 2:
        raise ValueError("outcome must contain exactly two nonmissing classes")

    # Only ECG features are used; the recording identifier is excluded.
    feature_cols = [c for c in data.columns if c.startswith("feature_")]
    if not feature_cols:
        raise ValueError("No feature_* columns found")
    X = data[feature_cols].apply(pd.to_numeric, errors="coerce")
    # Remove columns with no variation in this file to reduce needless work.
    X = X.loc[:, X.nunique(dropna=True) > 1]
    if X.shape[1] == 0:
        raise ValueError("No varying ECG features found")

    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        ExtraTreesClassifier(
            n_estimators=160,
            min_samples_leaf=2,
            max_features=0.5,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        ),
    )
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=421)
    scores = cross_val_score(model, X, y, scoring="roc_auc", cv=cv, n_jobs=1)
    return float(np.mean(scores))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate_auc(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
