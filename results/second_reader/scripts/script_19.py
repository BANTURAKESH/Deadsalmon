#!/usr/bin/env python3
"""Estimate new-mouse outcome AUC from protein measurements."""

import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline


def estimate_auc(path):
    data = pd.read_csv(path)
    if "outcome" not in data.columns:
        raise ValueError("Input CSV must contain an outcome column")
    features = [c for c in data.columns if c.startswith("feature_")]
    if not features:
        raise ValueError("Input CSV must contain feature_ columns")
    frame = data[features].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(data["outcome"], errors="coerce")
    valid = y.notna() & y.isin([0, 1])
    frame, y = frame.loc[valid].reset_index(drop=True), y.loc[valid].astype(int).reset_index(drop=True)
    if y.nunique() != 2 or len(y) < 10:
        raise ValueError("Need at least 10 labeled rows and both outcome classes")

    # Repeated stratified holdouts reduce sensitivity to one lucky partition.
    # sample_id is deliberately excluded: it identifies a row, not a protein.
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=214)
    sums = np.zeros(len(y), dtype=float)
    counts = np.zeros(len(y), dtype=int)
    for train, test in cv.split(frame, y):
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            ExtraTreesClassifier(
                n_estimators=250,
                min_samples_leaf=3,
                max_features="sqrt",
                class_weight="balanced",
                n_jobs=-1,
                random_state=214,
            ),
        )
        model.fit(frame.iloc[train], y.iloc[train])
        sums[test] += model.predict_proba(frame.iloc[test])[:, 1]
        counts[test] += 1
    return float(roc_auc_score(y, sums / counts))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate_auc(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as output:
        json.dump({"auc": auc}, output)
        output.write("\n")


if __name__ == "__main__":
    main()
