#!/usr/bin/env python3
"""Estimate out-of-sample AUC for the voice feature table."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score


def main(input_path, output_path):
    df = pd.read_csv(input_path)
    y = pd.to_numeric(df["outcome"], errors="raise").to_numpy()
    cols = [c for c in df.columns if c.startswith("feature_")]
    if not cols:
        raise ValueError("No feature_ columns found")
    X = df[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    # Univariate screening and regularized logistic regression are stable for
    # this small, wide dataset; all preprocessing is refit within each fold.
    k = min(5, X.shape[1])
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        SelectKBest(f_classif, k=k),
        StandardScaler(),
        LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000, solver="liblinear"),
    )
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=173)
    # Each held-out prediction is produced without fitting on its fold. Mean
    # fold AUC avoids treating the repeated predictions as independent rows.
    fold_aucs = []
    for train, test in cv.split(X, y):
        model.fit(X.iloc[train], y[train])
        p = model.predict_proba(X.iloc[test])[:, 1]
        fold_aucs.append(roc_auc_score(y[test], p))
    auc = float(np.mean(fold_aucs))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
