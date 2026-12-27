#!/usr/bin/env python3
"""Grouped cross-validation estimate of voice-feature discrimination."""
import json
import sys

import numpy as np
import pandas as pd
from deadsalmon import find_groups
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def estimate(path):
    data = pd.read_csv(path)
    if "outcome" not in data:
        raise ValueError("input must contain an outcome column")
    y = data["outcome"].to_numpy()
    columns = [c for c in data.columns if c.startswith("feature_")]
    if not columns:
        raise ValueError("input must contain feature_ columns")
    X = data[columns].replace([np.inf, -np.inf], np.nan)
    groups = find_groups(X).groups

    # Keep inferred repeat recordings together; all preprocessing and feature
    # selection happen within each training fold.
    k = min(40, X.shape[1])
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        SelectKBest(score_func=f_classif, k=k),
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced",
                           solver="liblinear", random_state=17),
    )
    fold_scores = []
    for seed in (17, 29, 43):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        pred = np.full(len(y), np.nan)
        for train, test in cv.split(X, y, groups):
            model.fit(X.iloc[train], y[train])
            pred[test] = model.predict_proba(X.iloc[test])[:, 1]
        fold_scores.append(roc_auc_score(y, pred))
    return float(np.mean(fold_scores))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    score = estimate(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as out:
        json.dump({"auc": score}, out)
        out.write("\n")
