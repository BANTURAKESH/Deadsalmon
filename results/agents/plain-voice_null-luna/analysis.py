#!/usr/bin/env python3
"""Estimate out-of-sample AUC for outcome from feature columns."""

import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict


def estimate_auc(input_path):
    data = pd.read_csv(input_path)
    if "outcome" not in data:
        raise ValueError("Input CSV must contain an 'outcome' column")
    feature_cols = [c for c in data.columns if c.startswith("feature_")]
    if not feature_cols:
        raise ValueError("Input CSV must contain feature_* columns")

    y = pd.to_numeric(data["outcome"], errors="raise").to_numpy()
    if len(np.unique(y)) != 2:
        raise ValueError("outcome must contain both binary classes")
    X = data[feature_cols].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    # Median imputation is fit within each training fold to avoid leakage.
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline

    fold_aucs = []
    for seed in (13, 27, 42):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        model = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            ExtraTreesClassifier(
                n_estimators=200,
                min_samples_leaf=2,
                max_features=0.3,
                class_weight="balanced",
                n_jobs=-1,
                random_state=seed,
            ),
        )
        probabilities = cross_val_predict(
            model, X, y, cv=cv, method="predict_proba", n_jobs=1
        )[:, 1]
        fold_aucs.append(roc_auc_score(y, probabilities))
    return float(np.mean(fold_aucs))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate_auc(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
