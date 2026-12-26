#!/usr/bin/env python3
"""Estimate out-of-sample mouse classification AUC from protein measurements."""

import json
import sys

import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline


def main(input_path: str, output_path: str) -> None:
    data = pd.read_csv(input_path)
    if "outcome" not in data:
        raise ValueError("Input must contain an 'outcome' column")
    feature_columns = [c for c in data.columns if c.startswith("feature_")]
    if not feature_columns:
        raise ValueError("Input must contain feature_ columns")

    X = data[feature_columns].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(data["outcome"], errors="raise")
    if y.isna().any() or y.nunique() != 2:
        raise ValueError("'outcome' must contain two nonmissing classes")
    smallest_class = int(y.value_counts().min())
    n_splits = min(5, smallest_class)
    if n_splits < 2:
        raise ValueError("Each outcome class needs at least two rows")

    # Imputation is fitted separately inside each training fold. sample_id is
    # intentionally excluded because it is an identifier, not a protein.
    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        ExtraTreesClassifier(
            n_estimators=300,
            min_samples_leaf=3,
            max_features=0.8,
            class_weight="balanced",
            n_jobs=-1,
            random_state=2026,
        ),
    )
    cv = RepeatedStratifiedKFold(
        n_splits=n_splits,
        n_repeats=5,
        random_state=2026,
    )
    scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=1)
    auc = float(scores.mean())
    with open(output_path, "w", encoding="utf-8") as output:
        json.dump({"auc": auc}, output)
        output.write("\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
