#!/usr/bin/env python3
"""Estimate new-patient outcome AUC from gene expression.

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
    required = {"outcome", "patient_id"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)))
    gene_cols = sorted(c for c in data.columns if c.startswith("gene_"))
    if not gene_cols:
        raise ValueError("No gene_ expression columns found")

    y = pd.to_numeric(data["outcome"], errors="raise").to_numpy()
    if not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2:
        raise ValueError("outcome must contain both 0 and 1")
    groups = data["patient_id"].to_numpy()
    X = data[gene_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if pd.isna(groups).any():
        raise ValueError("patient_id cannot be missing")
    patient_y = data.groupby("patient_id", sort=False)["outcome"].nunique()
    if (patient_y != 1).any():
        raise ValueError("Each patient_id must have one outcome value")

    n_groups = data["patient_id"].nunique()
    folds = min(5, n_groups)
    if folds < 2:
        raise ValueError("At least two patients are required")

    # Strong L2 shrinkage suits the p >> n setting and is fixed in advance.
    # Every transform is fit on training patients only.
    predictions = np.zeros((10, len(data)), dtype=float)
    for repeat in range(10):
        cv = StratifiedGroupKFold(n_splits=folds, shuffle=True,
                                  random_state=2026 + repeat)
        for train, test in cv.split(X, y, groups):
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(C=0.001, max_iter=2000, solver="liblinear"),
            )
            model.fit(X[train], y[train])
            predictions[repeat, test] = model.predict_proba(X[test])[:, 1]

    patient_frame = pd.DataFrame({
        "patient_id": np.tile(groups, 10),
        "outcome": np.tile(y, 10),
        "score": predictions.reshape(-1),
        "repeat": np.repeat(np.arange(10), len(data)),
    })
    repeat_aucs = []
    for _, part in patient_frame.groupby("repeat", sort=True):
        patients = part.groupby("patient_id", sort=False).agg(
            outcome=("outcome", "first"), score=("score", "mean"))
        repeat_aucs.append(roc_auc_score(patients["outcome"], patients["score"]))
    auc = float(np.mean(repeat_aucs))
    return auc


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate_auc(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as output:
        json.dump({"auc": auc}, output)
        output.write("\n")


if __name__ == "__main__":
    main()
