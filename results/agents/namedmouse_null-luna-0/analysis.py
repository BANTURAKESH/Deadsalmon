#!/usr/bin/env python3
"""Estimate mouse-level outcome AUC with cross-validation by mouse."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    feature_cols = [c for c in data.columns if c.startswith("feature_")]
    if not feature_cols or "outcome" not in data or "mouse_id" not in data:
        raise ValueError("Input must include feature_* columns, outcome, and mouse_id")
    if data["outcome"].isna().any():
        raise ValueError("outcome contains missing values")
    if (data.groupby("mouse_id")["outcome"].nunique() > 1).any():
        raise ValueError("Each mouse_id must have a single outcome")

    # Mouse is the independent unit. Aggregate repeated measurements before
    # validation so every held-out prediction is for a previously unseen mouse.
    grouped = data.groupby("mouse_id", sort=True)
    X = grouped[feature_cols].mean()
    y = grouped["outcome"].first().astype(int)
    counts = y.value_counts()
    n_splits = min(5, int(counts.min()))
    if n_splits < 2:
        raise ValueError("Need at least two mice in each outcome class")

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=2026)
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=3000, solver="liblinear", random_state=2026),
    )
    probabilities = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
    auc = float(roc_auc_score(y, probabilities))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
