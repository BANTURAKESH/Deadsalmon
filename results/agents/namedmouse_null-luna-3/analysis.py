#!/usr/bin/env python3
"""Estimate protein-profile AUC on previously unseen mice."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score


def main(input_path, output_path):
    df = pd.read_csv(input_path)
    features = [c for c in df.columns if c.startswith("feature_")]
    if not features or not {"mouse_id", "outcome"}.issubset(df.columns):
        raise ValueError("Input must contain mouse_id, outcome, and feature_* columns")

    # The outcome belongs to the mouse. Collapse the repeated measurements so
    # each mouse contributes exactly one independent observation to validation.
    grouped = df.groupby("mouse_id", sort=True)
    X = grouped[features].median().replace([np.inf, -np.inf], np.nan)
    y = grouped["outcome"].first().astype(int)
    if grouped["outcome"].nunique().max() != 1:
        raise ValueError("outcome must be constant within each mouse_id")
    if y.nunique() != 2 or y.value_counts().min() < 5:
        raise ValueError("Need at least five mice in each outcome class")

    # Nested, stratified CV chooses regularization using training mice only;
    # outer folds estimate performance on mice absent from model fitting.
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=1741)
    candidates = [
        (C, make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(C=C, max_iter=3000, class_weight="balanced")))
        for C in (0.01, 0.1, 1.0, 10.0, 100.0)
    ]
    predictions = np.full(len(y), np.nan)
    for train, test in outer.split(X, y):
        inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=941 + int(test[0]))
        best_score, best_model = -np.inf, None
        for _, model in candidates:
            scores = cross_val_score(model, X.iloc[train], y.iloc[train], cv=inner,
                                     scoring="roc_auc", n_jobs=1)
            score = float(np.mean(scores))
            if score > best_score:
                best_score, best_model = score, model
        best_model.fit(X.iloc[train], y.iloc[train])
        predictions[test] = best_model.predict_proba(X.iloc[test])[:, 1]
    auc = float(roc_auc_score(y, predictions))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
