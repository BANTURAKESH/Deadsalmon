#!/usr/bin/env python3
"""Estimate compound-level image classification AUC with grouped CV.

Usage: python3 analysis.py INPUT.csv OUTPUT.json
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def estimate_auc(path):
    data = pd.read_csv(path)
    feature_cols = [c for c in data.columns if c.startswith("feature_")]
    if not feature_cols:
        raise ValueError("No feature_ columns found")
    if not {"outcome", "compound_id"}.issubset(data.columns):
        raise ValueError("Input must contain outcome and compound_id columns")

    X = data[feature_cols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    y = data["outcome"].to_numpy()
    groups = data["compound_id"].astype(str).to_numpy()
    # A compound must have one label; otherwise grouping cannot define a
    # compound-level target unambiguously.
    labels_per_group = data.groupby("compound_id", sort=False)["outcome"].nunique()
    if (labels_per_group != 1).any():
        raise ValueError("Each compound_id must have a consistent outcome")
    n_groups = data["compound_id"].nunique()
    if n_groups < 5:
        raise ValueError("At least five compounds are needed for grouped CV")

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=1000, solver="lbfgs"),
    )
    # Repeated stratified folds keep all images from a compound together.
    # Aggregate image probabilities before scoring, since the target question
    # concerns performance on new compounds rather than new images.
    n_splits = min(5, int(labels_per_group.value_counts().min()))
    aucs = []
    for seed in range(10):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        pred = np.full(len(data), np.nan)
        for train, test in cv.split(X, y, groups):
            model.fit(X[train], y[train])
            pred[test] = model.predict_proba(X[test])[:, 1]
        scored = pd.DataFrame({
            "compound": groups,
            "outcome": y,
            "prediction": pred,
        }).groupby("compound", sort=False).agg(
            outcome=("outcome", "first"), prediction=("prediction", "mean")
        )
        aucs.append(roc_auc_score(scored["outcome"], scored["prediction"]))
    return float(np.mean(aucs))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate_auc(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
