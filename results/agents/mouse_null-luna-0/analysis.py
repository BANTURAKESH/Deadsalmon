#!/usr/bin/env python3
"""Estimate held-out-mouse ROC AUC from protein measurements."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline


def main(input_path, output_path):
    df = pd.read_csv(input_path)
    feature_cols = [c for c in df.columns if c.startswith("feature_")]
    if not feature_cols or "outcome" not in df:
        raise ValueError("Input must contain outcome and feature_* columns")
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(df["outcome"], errors="coerce").to_numpy()
    keep = np.isfinite(y) & np.isfinite(X).any(axis=1)
    X, y = X[keep], y[keep].astype(int)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("outcome must contain both 0 and 1")

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=1729)
    fold_auc = []
    for train, test in cv.split(X, y):
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            ExtraTreesClassifier(
                n_estimators=200,
                min_samples_leaf=3,
                max_features=0.7,
                class_weight="balanced",
                n_jobs=-1,
                random_state=1,
            ),
        )
        model.fit(X[train], y[train])
        fold_auc.append(roc_auc_score(y[test], model.predict_proba(X[test])[:, 1]))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"auc": float(np.mean(fold_auc))}, f)
        f.write("\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
