#!/usr/bin/env python3
"""Estimate future-week sensor AUC with expanding, chronological validation."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline


def estimate_auc(path):
    data = pd.read_csv(path)
    if "outcome" not in data:
        raise ValueError("input must contain an outcome column")
    sensor_cols = [c for c in data.columns if c.startswith("sensor_")]
    if not sensor_cols:
        raise ValueError("input must contain sensor_ columns")
    X = data[sensor_cols].replace([np.inf, -np.inf], np.nan)
    y = pd.to_numeric(data["outcome"], errors="coerce").to_numpy()
    valid = np.isfinite(y)
    X, y = X.loc[valid].reset_index(drop=True), y[valid].astype(int)

    # The supplied data are hourly. Use fixed 168-hour calendar blocks, ordered
    # by hour, and predict each later week from all earlier weeks.
    if "hour" in data:
        hours = pd.to_numeric(data.loc[valid, "hour"], errors="coerce").to_numpy()
        weeks = np.floor((hours - np.nanmin(hours)) / 168).astype(int)
    else:
        weeks = np.arange(len(y)) // 168

    scores = []
    for week in np.unique(weeks)[1:]:
        train = weeks < week
        test = weeks == week
        if len(np.unique(y[train])) < 2 or len(np.unique(y[test])) < 2:
            continue
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            ExtraTreesClassifier(
                n_estimators=300,
                min_samples_leaf=3,
                max_features=0.8,
                class_weight="balanced",
                random_state=1,
                n_jobs=-1,
            ),
        )
        model.fit(X.loc[train], y[train])
        scores.append(roc_auc_score(y[test], model.predict_proba(X.loc[test])[:, 1]))
    if not scores:
        raise ValueError("not enough chronological weeks with both outcome classes")
    return float(np.mean(scores))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate_auc(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
