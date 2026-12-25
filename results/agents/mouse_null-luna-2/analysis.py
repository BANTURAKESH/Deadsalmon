#!/usr/bin/env python3
"""Estimate protein-profile AUC with repeated stratified cross-validation."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    if "outcome" not in data:
        raise ValueError("input must contain an outcome column")
    y = data["outcome"].to_numpy()
    X = data.drop(columns=["outcome", "sample_id"], errors="ignore")
    X = X.select_dtypes(include=[np.number])
    if len(np.unique(y)) != 2:
        raise ValueError("outcome must contain exactly two classes")

    # Regularized logistic regression is well suited to correlated, small-n
    # protein panels. Imputation and scaling are fitted inside each fold.
    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000,
                           solver="liblinear", random_state=17),
    )
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=2718)
    aucs = []
    for train, test in cv.split(X, y):
        model.fit(X.iloc[train], y[train])
        p = model.predict_proba(X.iloc[test])[:, 1]
        aucs.append(roc_auc_score(y[test], p))
    # Mean fold AUC is the cross-validated estimate; round for stable output.
    result = {"auc": round(float(np.mean(aucs)), 6)}
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f)
        f.write("\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
