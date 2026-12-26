#!/usr/bin/env python3
"""Estimate patient-level ECG discrimination with grouped cross-validation."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline


def infer_groups(X):
    """Keep suspected repeat recordings in the same validation fold."""
    try:
        from deadsalmon import find_groups

        return np.asarray(find_groups(X).groups)
    except ImportError:
        return np.arange(len(X))


def estimate_auc(path):
    data = pd.read_csv(path)
    if "outcome" not in data:
        raise ValueError("Input CSV must contain an outcome column")
    y = data["outcome"].to_numpy()
    feature_columns = [c for c in data.columns if c.startswith("feature_")]
    if not feature_columns:
        raise ValueError("Input CSV must contain feature_ columns")
    X = data[feature_columns].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    groups = infer_groups(X)

    n_groups = len(np.unique(groups))
    n_splits = min(5, n_groups, int(np.bincount(y.astype(int)).min()))
    if n_splits < 2:
        raise ValueError("Need at least two groups and two examples per class")
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=177)
    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        ExtraTreesClassifier(
            n_estimators=300,
            min_samples_leaf=3,
            max_features=0.5,
            class_weight="balanced",
            n_jobs=-1,
            random_state=4,
        ),
    )
    predictions = np.full(len(y), np.nan)
    for train, test in cv.split(X, y, groups):
        model.fit(X.iloc[train], y[train])
        predictions[test] = model.predict_proba(X.iloc[test])[:, 1]
    if not np.isfinite(predictions).all():
        raise RuntimeError("Cross-validation did not predict every row")
    return float(roc_auc_score(y, predictions))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate_auc(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
