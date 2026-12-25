#!/usr/bin/env python3
"""Estimate sensor-only discrimination on later operating weeks."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score


def estimate(path):
    data = pd.read_csv(path)
    sensors = sorted(c for c in data.columns if c.startswith("sensor_"))
    if not sensors or "outcome" not in data or "hour" not in data:
        raise ValueError("input must contain hour, outcome, and sensor_* columns")
    data = data.sort_values("hour", kind="stable").reset_index(drop=True)
    X = data[sensors].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    y = data["outcome"].to_numpy()
    # Hold out successive 168-hour operating weeks; each prediction is made
    # using only data from earlier weeks, as in deployment to a new week.
    week = np.floor((data["hour"].to_numpy() - data["hour"].min()) / 168).astype(int)
    aucs, weights = [], []
    for w in np.sort(np.unique(week))[1:]:
        train, test = week < w, week == w
        if len(np.unique(y[train])) < 2 or len(np.unique(y[test])) < 2:
            continue
        model = RandomForestClassifier(
            n_estimators=400, min_samples_leaf=5, max_features=0.7,
            class_weight="balanced_subsample", n_jobs=-1, random_state=42,
        )
        model.fit(X[train], y[train])
        score = model.predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y[test], score))
        weights.append(int(test.sum()))
    if not aucs:
        raise ValueError("not enough weeks with both outcome classes for evaluation")
    return float(np.average(aucs, weights=weights))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    result = {"auc": estimate(sys.argv[1])}
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump(result, f)
        f.write("\n")
