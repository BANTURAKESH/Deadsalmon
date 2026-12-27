#!/usr/bin/env python3
"""Estimate new-mouse ROC AUC with nested, repeated stratified cross-validation."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main(input_path, output_path):
    df = pd.read_csv(input_path)
    if "outcome" not in df:
        raise ValueError("Input must contain outcome")
    features = [c for c in df.columns if c not in ("outcome", "sample_id")]
    if not features:
        raise ValueError("No feature columns found")
    X = df[features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    y = pd.to_numeric(df["outcome"], errors="raise").to_numpy()
    if len(np.unique(y)) != 2:
        raise ValueError("outcome must contain both binary classes")

    # Preprocessing is fit within each training fold. Inner CV tunes regularization;
    # repeated outer folds estimate performance on held-out mice.
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=20261224)
    scores = []
    for train, test in outer.split(X, y):
        pipe = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
            LogisticRegression(solver="liblinear", max_iter=2000, random_state=0),
        )
        inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=1729)
        search = GridSearchCV(
            pipe, {"logisticregression__C": [0.01, 0.1, 1.0, 10.0]},
            scoring="roc_auc", cv=inner, n_jobs=1, refit=True,
        )
        search.fit(X.iloc[train], y[train])
        p = search.predict_proba(X.iloc[test])[:, 1]
        scores.append(roc_auc_score(y[test], p))
    auc = float(np.mean(scores))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
