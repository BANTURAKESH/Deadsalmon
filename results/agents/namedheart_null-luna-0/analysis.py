#!/usr/bin/env python3
"""Estimate patient-level ECG discrimination with grouped out-of-fold predictions."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score


def main(input_path, output_path):
    df = pd.read_csv(input_path)
    if "outcome" not in df:
        raise ValueError("Input must contain outcome")
    y = df["outcome"].astype(int).to_numpy()
    cols = [c for c in df.columns if c.startswith("feature_")]
    if not cols:
        raise ValueError("No feature_* columns found")
    X = df[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    groups = df["patient_id"].astype(str).to_numpy() if "patient_id" in df else np.arange(len(df)).astype(str)
    if len(np.unique(y)) != 2:
        raise ValueError("outcome must have two classes")
    n_groups = len(np.unique(groups))
    folds = min(5, n_groups)
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=2718)

    models = [
        make_pipeline(SimpleImputer(strategy="median", add_indicator=True), VarianceThreshold(), StandardScaler(), LogisticRegression(C=0.03, max_iter=3000, class_weight="balanced")),
        make_pipeline(SimpleImputer(strategy="median", add_indicator=True), VarianceThreshold(), StandardScaler(), LogisticRegression(C=0.3, max_iter=3000, class_weight="balanced")),
        make_pipeline(SimpleImputer(strategy="median", add_indicator=True), VarianceThreshold(), StandardScaler(), SVC(C=0.3, kernel="rbf", probability=True, class_weight="balanced", random_state=2718)),
        make_pipeline(SimpleImputer(strategy="median", add_indicator=True), VarianceThreshold(), ExtraTreesClassifier(n_estimators=250, min_samples_leaf=3, max_features=0.35, class_weight="balanced", n_jobs=-1, random_state=2718)),
    ]
    oof_predictions = []
    for model in models:
        oof = np.full(len(y), np.nan)
        for tr, te in cv.split(X, y, groups):
            model.fit(X.iloc[tr], y[tr])
            oof[te] = model.predict_proba(X.iloc[te])[:, 1]
        oof_predictions.append(oof)
    # Conservative fixed ensemble of complementary linear, kernel, and tree models.
    # Average ranks reduces calibration differences and protects against a single fit.
    from scipy.stats import rankdata
    ranked = np.mean([rankdata(s) / len(s) for s in oof_predictions], axis=0)
    p = pd.DataFrame({"group": groups, "y": y, "s": ranked}).groupby("group", sort=False).agg(y=("y", "first"), s=("s", "mean"))
    auc = float(roc_auc_score(p.y, p.s))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
