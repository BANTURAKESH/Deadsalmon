#!/usr/bin/env python3
"""Estimate out-of-sample ECG discrimination with repeated cross-validation."""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline


def estimate_auc(input_path: str) -> float:
    data = pd.read_csv(input_path)
    if "outcome" not in data.columns:
        raise ValueError("Input CSV must contain an 'outcome' column")
    feature_columns = [c for c in data.columns if c.startswith("feature_")]
    if not feature_columns:
        raise ValueError("Input CSV must contain feature_ columns")

    X = data[feature_columns].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(data["outcome"], errors="raise").to_numpy()
    if len(np.unique(y)) != 2:
        raise ValueError("outcome must contain exactly two classes")

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        ExtraTreesClassifier(
            n_estimators=250,
            max_features=0.30,
            min_samples_leaf=3,
            class_weight="balanced",
            n_jobs=-1,
            random_state=41,
        ),
    )
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=2026)
    scores = []
    for train_idx, test_idx in cv.split(X, y):
        model.fit(X.iloc[train_idx], y[train_idx])
        scores.append(roc_auc_score(y[test_idx], model.predict_proba(X.iloc[test_idx])[:, 1]))
    return float(np.mean(scores))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_csv")
    parser.add_argument("output_json")
    args = parser.parse_args()
    auc = estimate_auc(args.input_csv)
    with open(args.output_json, "w", encoding="utf-8") as output:
        json.dump({"auc": auc}, output)


if __name__ == "__main__":
    main()
