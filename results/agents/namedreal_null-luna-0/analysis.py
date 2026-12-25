#!/usr/bin/env python3
"""Estimate out-of-patient ROC AUC for acoustic features."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


def main(input_path, output_path):
    df = pd.read_csv(input_path)
    feature_cols = [c for c in df.columns if c.startswith("feature_")]
    if not feature_cols or "outcome" not in df:
        raise ValueError("Expected outcome and feature_* columns")
    x = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    y = df["outcome"].astype(int).to_numpy()
    # Grouped, stratified folds estimate performance on previously unseen patients.
    groups = df["patient_id"].astype(str).to_numpy() if "patient_id" in df else np.arange(len(df))
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=1729)
    pred = np.full(len(df), np.nan)
    for train, test in splitter.split(x, y, groups):
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=0.01, solver="liblinear", max_iter=1000),
        )
        model.fit(x.iloc[train], y[train])
        pred[test] = model.predict_proba(x.iloc[test])[:, 1]
    auc = float(roc_auc_score(y, pred))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
