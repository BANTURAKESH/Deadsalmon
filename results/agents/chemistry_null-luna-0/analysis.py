#!/usr/bin/env python3
"""Estimate held-out AUC for the blood chemistry feature table."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    if "outcome" not in data:
        raise ValueError("Input CSV must contain an 'outcome' column")
    y = data["outcome"].to_numpy()
    X = data.drop(columns=["outcome", "sample_id"], errors="ignore")
    X = X.apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    if len(np.unique(y)) != 2:
        raise ValueError("Outcome must contain exactly two classes")

    # All selection, scaling, and tuning are refit inside each training fold.
    model = Pipeline([
        ("select", SelectKBest(score_func=f_classif)),
        ("scale", StandardScaler()),
        ("lr", LogisticRegression(solver="liblinear", max_iter=1500)),
    ])
    params = {
        "select__k": [10, 30, 100, 300, "all"],
        "lr__C": [0.01, 0.1, 1.0, 10.0],
    }
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=174)
    scores = []
    for train, test in outer.split(X, y):
        search = GridSearchCV(model, params, scoring="roc_auc", cv=3, n_jobs=1,
                              refit=True, error_score="raise")
        search.fit(X[train], y[train])
        scores.append(roc_auc_score(y[test], search.predict_proba(X[test])[:, 1]))
    # Mean fold AUC across repeated, stratified held-out partitions.
    auc = float(np.mean(scores))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
