#!/usr/bin/env python3
"""Estimate patient-held-out ECG classification AUC from a CSV file."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main(input_path, output_path):
    df = pd.read_csv(input_path)
    feature_cols = [c for c in df.columns if c.startswith("feature_")]
    if not feature_cols or "outcome" not in df:
        raise ValueError("Input must contain outcome and feature_* columns")
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(df["outcome"], errors="raise").to_numpy()
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("outcome must contain both 0 and 1")
    grouped = "patient_id" in df.columns and df["patient_id"].nunique() < len(df)
    groups = df["patient_id"].to_numpy() if grouped else None
    c_grid = (0.001, 0.01, 0.1, 1.0, 10.0)
    outer = (StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=41)
             if grouped else StratifiedKFold(n_splits=5, shuffle=True, random_state=41))
    pred = np.full(len(y), np.nan)

    for train, test in outer.split(X, y, groups):
        inner_groups = groups[train] if grouped else None
        inner = (StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=19)
                 if grouped else StratifiedKFold(n_splits=4, shuffle=True, random_state=19))
        scores = []
        for c in c_grid:
            fold_auc = []
            for a, b in inner.split(X.iloc[train], y[train], inner_groups):
                model = make_pipeline(
                    SimpleImputer(strategy="median", add_indicator=True),
                    StandardScaler(),
                    LogisticRegression(C=c, max_iter=2500, solver="liblinear"),
                )
                model.fit(X.iloc[train].iloc[a], y[train][a])
                fold_auc.append(roc_auc_score(y[train][b], model.predict_proba(X.iloc[train].iloc[b])[:, 1]))
            scores.append(float(np.mean(fold_auc)))
        best_c = c_grid[int(np.argmax(scores))]
        model = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
            LogisticRegression(C=best_c, max_iter=2500, solver="liblinear"),
        )
        model.fit(X.iloc[train], y[train])
        pred[test] = model.predict_proba(X.iloc[test])[:, 1]

    auc = float(roc_auc_score(y, pred))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
