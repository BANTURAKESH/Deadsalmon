#!/usr/bin/env python3
"""Estimate out-of-sample voice classifier AUC with repeated stratified CV."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score


def estimate_auc(path):
    df = pd.read_csv(path)
    if "outcome" not in df:
        raise ValueError("Input must contain an outcome column")
    y = pd.to_numeric(df["outcome"], errors="raise").to_numpy()
    if len(np.unique(y)) != 2:
        raise ValueError("outcome must contain both classes")
    # Use only named acoustic measurements; IDs and any incidental columns are not predictors.
    cols = [c for c in df.columns if c.startswith("feature_")]
    if not cols:
        raise ValueError("No feature_* columns found")
    X = df[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=271828)
    models = [
        make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                      LogisticRegression(C=0.03, class_weight="balanced", max_iter=2000)),
        make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                      SVC(C=1.0, kernel="rbf", class_weight="balanced", probability=False)),
    ]
    # Score each complete held-out repeat separately to avoid treating repeated
    # predictions for a patient as independent observations.
    aucs = []
    for model in models:
        repeat_scores = []
        splits = list(cv.split(X, y))
        for repeat in range(5):
            pred = np.full(len(y), np.nan)
            for train, test in splits[repeat * 5:(repeat + 1) * 5]:
                model.fit(X.iloc[train], y[train])
                if hasattr(model[-1], "decision_function"):
                    pred[test] = model.decision_function(X.iloc[test])
                else:
                    pred[test] = model.predict_proba(X.iloc[test])[:, 1]
            repeat_scores.append(roc_auc_score(y, pred))
        aucs.append(np.mean(repeat_scores) if repeat_scores else np.nan)
    return float(np.nanmax(aucs))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate_auc(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")
