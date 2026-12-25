#!/usr/bin/env python3
"""Estimate patient-level gene-expression AUC with nested cross-validation."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main(input_path, output_path):
    frame = pd.read_csv(input_path)
    gene_cols = [c for c in frame.columns if c.startswith("gene_")]
    if not gene_cols or "outcome" not in frame or "patient_id" not in frame:
        raise ValueError("Input must contain gene_* columns, outcome, and patient_id")
    if frame["outcome"].isna().any():
        raise ValueError("outcome contains missing values")
    # Repeated visits are measurements of the same patient, not independent people.
    if frame.groupby("patient_id")["outcome"].nunique().max() != 1:
        raise ValueError("outcome is inconsistent across samples from a patient")
    patient = frame.groupby("patient_id", sort=True).agg(
        {**{c: "mean" for c in gene_cols}, "outcome": "first"}
    )
    X = patient[gene_cols].to_numpy(dtype=float)
    y = patient["outcome"].to_numpy(dtype=int)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("outcome must contain both 0 and 1")

    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("select", SelectKBest(score_func=f_classif)),
        ("model", LogisticRegression(solver="liblinear", max_iter=1000)),
    ])
    grid = {
        "select__k": [10, 30, 100, 300, "all"],
        "model__C": [0.001, 0.01, 0.1, 1.0, 10.0],
    }
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
    inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=41)
    tuned = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner,
                         n_jobs=1, refit=True, error_score="raise")
    pred = cross_val_predict(tuned, X, y, cv=outer, method="predict_proba", n_jobs=1)[:, 1]
    auc = float(roc_auc_score(y, pred))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")
    return auc, len(patient), int(y.sum()), len(gene_cols)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
