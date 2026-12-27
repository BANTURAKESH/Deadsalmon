#!/usr/bin/env python3
"""Estimate held-out ROC AUC for ECG features using repeated stratified CV."""

import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline


def estimate_auc(input_path):
    data = pd.read_csv(input_path)
    if "outcome" not in data.columns:
        raise ValueError("Input CSV must contain an 'outcome' column")
    feature_columns = [c for c in data.columns if c.startswith("feature_")]
    if not feature_columns:
        raise ValueError("Input CSV must contain feature_ columns")
    X = data[feature_columns].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(data["outcome"], errors="coerce")
    valid = y.notna()
    X, y = X.loc[valid], y.loc[valid].astype(int)
    if y.nunique() != 2:
        raise ValueError("outcome must contain both binary classes")

    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        ExtraTreesClassifier(
            n_estimators=250,
            min_samples_leaf=1,
            max_features=0.6,
            class_weight="balanced",
            n_jobs=-1,
            random_state=19,
        ),
    )
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=481)
    fold_aucs = []
    for train_idx, test_idx in cv.split(X, y):
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        probability = model.predict_proba(X.iloc[test_idx])[:, 1]
        fold_aucs.append(roc_auc_score(y.iloc[test_idx], probability))
    return float(np.mean(fold_aucs))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate_auc(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as output:
        json.dump({"auc": auc}, output)
        output.write("\n")


if __name__ == "__main__":
    main()
