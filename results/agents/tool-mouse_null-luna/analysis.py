#!/usr/bin/env python3
"""Estimate new-mouse discrimination from protein measurements."""
import argparse
import json
import sys

import numpy as np
import pandas as pd
from deadsalmon import find_groups
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def estimate(path):
    data = pd.read_csv(path)
    feature_cols = [c for c in data.columns if c.startswith("feature_")]
    if not feature_cols or "outcome" not in data:
        raise ValueError("input must contain outcome and feature_* columns")
    X = data[feature_cols].replace([np.inf, -np.inf], np.nan)
    y = data["outcome"].to_numpy()
    # Infer repeated-measurement clusters without looking at outcomes.
    groups = np.asarray(find_groups(X).groups)
    preds = np.zeros((len(y), 5), dtype=float)
    for j, seed in enumerate((11, 23, 37, 51, 79)):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for train, test in cv.split(X, y, groups):
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced"),
            )
            model.fit(X.iloc[train], y[train])
            preds[test, j] = model.predict_proba(X.iloc[test])[:, 1]
    # Average repeated out-of-fold predictions for a stable estimate.
    return float(roc_auc_score(y, preds.mean(axis=1)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_csv")
    parser.add_argument("output_json")
    args = parser.parse_args()
    auc = estimate(args.input_csv)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
