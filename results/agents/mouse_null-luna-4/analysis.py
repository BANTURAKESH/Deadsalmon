#!/usr/bin/env python3
"""Estimate held-out AUC for protein features predicting mouse outcome."""
import json
import sys

import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline


def estimate_auc(path):
    data = pd.read_csv(path)
    y = data["outcome"].astype(int)
    feature_cols = [c for c in data.columns if c.startswith("feature_")]
    if not feature_cols:
        raise ValueError("No feature_ columns found")
    X = data[feature_cols].apply(pd.to_numeric, errors="coerce")
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=20261224)
    scores = []
    for train, test in cv.split(X, y):
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            ExtraTreesClassifier(
                n_estimators=200,
                min_samples_leaf=3,
                max_features=0.7,
                class_weight="balanced",
                n_jobs=-1,
                random_state=17,
            ),
        )
        model.fit(X.iloc[train], y.iloc[train])
        scores.append(roc_auc_score(y.iloc[test], model.predict_proba(X.iloc[test])[:, 1]))
    return float(sum(scores) / len(scores))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate_auc(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
