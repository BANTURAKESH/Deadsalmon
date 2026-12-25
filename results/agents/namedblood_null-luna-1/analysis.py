#!/usr/bin/env python3
"""Estimate new-patient gene-expression AUC with patient-grouped nested CV."""
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import roc_auc_score


def estimate(path):
    df = pd.read_csv(path)
    if not {"patient_id", "outcome"}.issubset(df.columns):
        raise ValueError("Input must contain patient_id and outcome columns")
    genes = [c for c in df.columns if c.startswith("gene_")]
    if not genes:
        raise ValueError("No gene_* columns found")
    df[genes] = df[genes].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=["patient_id", "outcome"])
    grouped = df.groupby("patient_id", sort=False)
    if (grouped["outcome"].nunique() > 1).any():
        raise ValueError("Outcome varies within patient_id")
    # Average visits so each independent patient contributes one observation.
    X = grouped[genes].mean().to_numpy(dtype=float)
    y = grouped["outcome"].first().to_numpy(dtype=int)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("outcome must contain both 0 and 1")
    n_splits = min(5, int(np.bincount(y).min()))
    if n_splits < 3:
        raise ValueError("Need at least three patients in each outcome class")

    # Repeated stratified outer folds reduce split noise. Hyperparameter choice,
    # imputation, and scaling are all confined to each outer training partition.
    pred_sum = np.zeros(len(y), dtype=float)
    pred_n = np.zeros(len(y), dtype=int)
    c_grid = {
        "selectkbest__k": [5, 20, 100, 500, "all"],
        "logisticregression__C": [0.01, 0.1, 1.0, 100.0],
    }
    for repeat in range(5):
        outer = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=173 + repeat)
        for train, test in outer.split(X, y):
            inner_splits = min(3, int(np.bincount(y[train]).min()))
            inner = StratifiedKFold(n_splits=inner_splits, shuffle=True,
                                    random_state=931 + repeat)
            pipe = make_pipeline(
                SimpleImputer(strategy="median"), StandardScaler(),
                SelectKBest(score_func=f_classif),
                LogisticRegression(solver="liblinear", max_iter=2000, random_state=0))
            search = GridSearchCV(pipe, c_grid, scoring="roc_auc", cv=inner,
                                  n_jobs=1, refit=True)
            search.fit(X[train], y[train])
            pred_sum[test] += search.predict_proba(X[test])[:, 1]
            pred_n[test] += 1
    return float(roc_auc_score(y, pred_sum / pred_n))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_csv")
    parser.add_argument("output_json")
    args = parser.parse_args()
    auc = estimate(args.input_csv)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
