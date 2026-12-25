#!/usr/bin/env python3
"""Patient-level, leave-one-patient-out gene-expression AUC analysis."""
import argparse
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def patient_data(path):
    df = pd.read_csv(path)
    required = {"patient_id", "outcome"}
    if not required.issubset(df.columns):
        raise ValueError("Input must contain patient_id and outcome columns")
    genes = [c for c in df.columns if c.startswith("gene_")]
    if not genes:
        raise ValueError("No gene_* columns found")
    # Outcomes are patient-level; never treat repeated cells as independent cases.
    groups = df.groupby("patient_id", sort=False, dropna=False)
    if (groups.outcome.nunique(dropna=False) > 1).any():
        raise ValueError("outcome must be constant within each patient")
    X = groups[genes].mean().to_numpy(dtype=float)
    y = groups.outcome.first().to_numpy()
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("outcome must contain both 0 and 1")
    return X, y


def loo_scores(X, y):
    # Strong L2 shrinkage is appropriate for 2,000 correlated features and 20
    # independent patients. Imputation and scaling are learned within each fold.
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.01, solver="liblinear", max_iter=2000),
    )
    scores = np.empty(len(y), dtype=float)
    for i in range(len(y)):
        train = np.arange(len(y)) != i
        model.fit(X[train], y[train])
        scores[i] = model.decision_function(X[[i]])[0]
    return scores


def calculate_auc(X, y):
    return float(roc_auc_score(y, loo_scores(X, y)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_csv")
    parser.add_argument("output_json")
    args = parser.parse_args()
    X, y = patient_data(args.input_csv)
    auc = calculate_auc(X, y)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"analysis failed: {exc}", file=sys.stderr)
        raise
