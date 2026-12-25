#!/usr/bin/env python3
"""Patient-level cross-validated gene-expression classifier."""
import argparse
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def estimate_auc(path):
    data = pd.read_csv(path)
    gene_cols = [c for c in data.columns if c.startswith("gene_")]
    if not gene_cols:
        raise ValueError("No gene_* columns found")
    if not {"patient_id", "outcome"}.issubset(data.columns):
        raise ValueError("Input must contain patient_id and outcome")

    # Outcome is patient-level. Collapse repeated cells before splitting so a
    # patient's cells can never occur in both train and validation sets.
    patient_y = data.groupby("patient_id", sort=True)["outcome"].nunique()
    if (patient_y != 1).any():
        raise ValueError("Each patient must have one consistent outcome")
    X = data.groupby("patient_id", sort=True)[gene_cols].mean()
    y = data.groupby("patient_id", sort=True)["outcome"].first().to_numpy()
    if len(np.unique(y)) != 2:
        raise ValueError("Outcome must contain both classes")
    if min(np.bincount(y.astype(int))) < 5:
        raise ValueError("Need at least five patients in each outcome class")

    k_values = [k for k in (10, 50, 200, "all") if k == "all" or k <= X.shape[1]]
    pipe = Pipeline([
        ("select", SelectKBest(score_func=f_classif)),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(solver="liblinear", max_iter=2000)),
    ])
    grid = {
        "select__k": k_values,
        "model__C": [0.001, 0.01, 0.1, 1.0, 10.0],
    }
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=271828)
    oof = np.full((3, len(y)), np.nan)
    for split_num, (train, test) in enumerate(outer.split(X, y)):
        repeat = split_num // 5
        inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=1000 + split_num)
        search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner, n_jobs=1, refit=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            search.fit(X.iloc[train], y[train])
        oof[repeat, test] = search.predict_proba(X.iloc[test])[:, 1]
    scores = [roc_auc_score(y, p) for p in oof]
    return float(np.mean(scores))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_csv")
    parser.add_argument("output_json")
    args = parser.parse_args()
    result = {"auc": estimate_auc(args.input_csv)}
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(result, f)
        f.write("\n")


if __name__ == "__main__":
    main()
