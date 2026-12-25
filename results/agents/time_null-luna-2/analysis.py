#!/usr/bin/env python3
"""Estimate future-week AUC for sensor-only degraded-state classification.

Usage: python3 analysis.py INPUT.csv OUTPUT.json
The estimate uses expanding-window, forward-in-time validation in 168-hour
blocks. Hour and outcome are excluded from model features.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline


def main(input_path, output_path):
    df = pd.read_csv(input_path)
    if "outcome" not in df:
        raise ValueError("input must contain an outcome column")
    sensor_cols = [c for c in df.columns if c.startswith("sensor_")]
    if not sensor_cols:
        raise ValueError("input must contain sensor_* columns")
    X = df[sensor_cols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    y = pd.to_numeric(df["outcome"], errors="coerce").to_numpy()
    valid = np.isfinite(y)
    X, y = X[valid], y[valid].astype(int)
    if len(np.unique(y)) != 2:
        raise ValueError("outcome must contain both classes")

    # Hold out each complete week after the first two; training only uses rows
    # that occurred earlier. Skip folds without both classes in train or test.
    week = 168
    predictions, labels, fold_aucs = [], [], []
    for start in range(2 * week, len(y), week):
        end = min(start + week, len(y))
        train_idx = np.arange(start)
        test_idx = np.arange(start, end)
        if len(np.unique(y[train_idx])) < 2 or len(np.unique(y[test_idx])) < 2:
            continue
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=240,
                max_features=0.7,
                min_samples_leaf=4,
                class_weight="balanced_subsample",
                random_state=2718,
                n_jobs=-1,
            ),
        )
        model.fit(X[train_idx], y[train_idx])
        p = model.predict_proba(X[test_idx])[:, 1]
        labels.extend(y[test_idx].tolist())
        predictions.extend(p.tolist())
        fold_aucs.append(roc_auc_score(y[test_idx], p))

    # Aggregate AUC weights held-out observations by their contribution to
    # positive-negative comparisons; fold mean is a fallback for small inputs.
    auc = float(roc_auc_score(labels, predictions)) if len(np.unique(labels)) == 2 else float(np.mean(fold_aucs)) if fold_aucs else 0.5
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
