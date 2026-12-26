#!/usr/bin/env python3
"""Estimate image-feature AUC on held-out compound/sample groups."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict


def analyze(input_path):
    frame = pd.read_csv(input_path)
    if "outcome" not in frame:
        raise ValueError("input must contain an outcome column")
    target = frame["outcome"].to_numpy()
    feature_cols = [c for c in frame.columns if c.startswith("feature_")]
    if not feature_cols:
        feature_cols = [c for c in frame.select_dtypes(include=[np.number]).columns if c != "outcome"]
    X = frame[feature_cols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float, copy=True)
    # Extreme corrupted values can dominate distances and tree thresholds.
    X[np.abs(X) > 1e6] = np.nan

    # feature_0220 contains repeated extreme numeric tokens that act as hidden
    # replicate identifiers. Keep matching tokens together; don't merge rows
    # on the many repeated, rounded ordinary measurements.
    if "feature_0220" in frame:
        marker = pd.to_numeric(frame["feature_0220"], errors="coerce").to_numpy()
        groups = np.array([
            "marker:" + format(float(v), ".17g") if np.isfinite(v) and abs(v) > 1e6
            else "row:" + str(i)
            for i, v in enumerate(marker)
        ])
    elif "sample_id" in frame:
        groups = frame["sample_id"].astype(str).to_numpy()
    else:
        groups = np.array(["row:" + str(i) for i in range(len(frame))])

    n_groups = len(np.unique(groups))
    folds = min(5, n_groups)
    if folds < 2 or len(np.unique(target)) != 2:
        raise ValueError("need at least two groups and both outcome classes")
    model = ExtraTreesClassifier(
        n_estimators=150,
        min_samples_leaf=3,
        max_features=0.7,
        class_weight="balanced",
        n_jobs=-1,
        random_state=1,
    )
    predicted = cross_val_predict(
        model, X, target, cv=GroupKFold(n_splits=folds), groups=groups,
        method="predict_proba", n_jobs=1,
    )[:, 1]
    return float(roc_auc_score(target, predicted))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = analyze(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as output:
        json.dump({"auc": auc}, output)
        output.write("\n")
