#!/usr/bin/env python3
"""Estimate mouse-level protein classification AUC with nested grouped CV."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def estimate_auc(path):
    data = pd.read_csv(path)
    feature_cols = [c for c in data.columns if c.startswith("feature_")]
    required = {"mouse_id", "outcome"}
    if not feature_cols or not required.issubset(data.columns):
        raise ValueError("Input must contain mouse_id, outcome, and feature_* columns")

    X = data[feature_cols].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(data["outcome"], errors="raise").astype(int)
    groups = data["mouse_id"].astype(str)
    if y.nunique() != 2 or groups.nunique() < 10:
        raise ValueError("Need two outcome classes and at least 10 distinct mice")
    if (data.groupby(groups)["outcome"].nunique() > 1).any():
        raise ValueError("Outcome must be constant within each mouse")

    # Each outer fold holds out entire mice. The inner grouped folds choose
    # regularization strength without using held-out mice.
    base = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(solver="liblinear", max_iter=2000),
    )
    c_values = {"logisticregression__C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]}
    repeat_aucs = []
    n_splits = min(5, int(groups.nunique() // 2))
    for seed in range(10):
        outer = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=1729 + seed)
        oof = np.full(len(data), np.nan)
        for train, test in outer.split(X, y, groups):
            inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=2718 + seed)
            inner_splits = list(inner.split(X.iloc[train], y.iloc[train], groups.iloc[train]))
            search = GridSearchCV(base, c_values, scoring="roc_auc", cv=inner_splits, n_jobs=1)
            search.fit(X.iloc[train], y.iloc[train])
            oof[test] = search.predict_proba(X.iloc[test])[:, 1]
        # A mouse is the prediction unit: average its repeated measurement scores.
        scored = pd.DataFrame({"mouse": groups, "y": y, "p": oof}).groupby("mouse", sort=False).agg(
            y=("y", "first"), p=("p", "mean")
        )
        repeat_aucs.append(roc_auc_score(scored["y"], scored["p"]))
    return float(np.mean(repeat_aucs))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate_auc(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
