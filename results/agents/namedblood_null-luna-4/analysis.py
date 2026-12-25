#!/usr/bin/env python3
"""Grouped cross-validated gene-expression classifier; writes a JSON AUC."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def estimate_auc(path):
    df = pd.read_csv(path)
    genes = [c for c in df.columns if c.startswith("gene_")]
    if not genes or "outcome" not in df:
        raise ValueError("Input must contain gene_* columns and outcome")
    X = df[genes].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    y = df.outcome.to_numpy(int)
    groups = df.patient_id.to_numpy() if "patient_id" in df else np.arange(len(y))
    if len(np.unique(y)) != 2:
        raise ValueError("outcome must contain both classes")
    # Feature ranking is redone inside each training fold to prevent leakage.
    # A compact sparse panel is appropriate for a small-patient, p>>n study.
    fold_m = min(5, np.unique(groups[y == 0]).size, np.unique(groups[y == 1]).size)
    if fold_m < 2:
        raise ValueError("Need at least two patients per outcome class")
    cv = StratifiedGroupKFold(n_splits=fold_m, shuffle=True, random_state=2718)
    pred_sum = np.zeros(len(y), dtype=float)
    pred_count = np.zeros(len(y), dtype=int)
    k = min(25, X.shape[1])
    # Repeat the grouped split to reduce dependence on one arbitrary partition.
    for seed in (2718, 811, 2027, 4591, 73):
        cv = StratifiedGroupKFold(n_splits=fold_m, shuffle=True, random_state=seed)
        for train, test in cv.split(X, y, groups):
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                SelectKBest(f_classif, k=k),
                StandardScaler(),
                LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced", solver="liblinear"),
            )
            model.fit(X[train], y[train])
            pred_sum[test] += model.predict_proba(X[test])[:, 1]
            pred_count[test] += 1
    if (pred_count == 0).any():
        raise RuntimeError("Cross-validation did not score every row")
    pred = pred_sum / pred_count
    return float(roc_auc_score(y, pred))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    result = {"auc": estimate_auc(sys.argv[1])}
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump(result, f)
        f.write("\n")
