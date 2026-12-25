#!/usr/bin/env python3
"""Estimate person-level generalization AUC from a CSV with outcome and chemistry features."""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main(input_path, output_path):
    df = pd.read_csv(input_path)
    if "outcome" not in df:
        raise ValueError("Input must contain an outcome column")
    y = df["outcome"].to_numpy()
    if len(np.unique(y)) != 2:
        raise ValueError("outcome must contain both classes")
    # IDs and outcome itself are never predictors. Only numeric columns can be chemistry.
    drop = {"outcome", "sample_id", "person_id"}
    cols = [c for c in df.columns if c not in drop and pd.api.types.is_numeric_dtype(df[c])]
    if not cols:
        raise ValueError("No numeric feature columns found")
    X = df[cols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    groups = df["person_id"].astype(str).to_numpy() if "person_id" in df else np.arange(len(df))
    # Repeated measurements from one person must never cross a train/test boundary.
    # Repeated stratified group folds yield a less split-sensitive estimate than one split.
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2718)
    c_grid = (0.001, 0.01, 0.1, 1.0, 10.0)
    predictions = np.full((3, len(y)), np.nan)
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    for repeat in range(3):
        outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2718 + repeat)
        for train, test in outer.split(X, y, groups):
            inner_groups = groups[train]
            # Tune C using only the outer training people.
            inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=9000 + repeat)
            scores = []
            for c in c_grid:
                fold_scores = []
                for it, iv in inner.split(X[train], y[train], inner_groups):
                    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                          LogisticRegression(C=c, penalty="l2", solver="liblinear", max_iter=1000))
                    model.fit(X[train][it], y[train][it])
                    p = model.predict_proba(X[train][iv])[:, 1]
                    fold_scores.append(roc_auc_score(y[train][iv], p))
                scores.append(float(np.mean(fold_scores)))
            best_c = c_grid[int(np.argmax(scores))]
            model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                  LogisticRegression(C=best_c, penalty="l2", solver="liblinear", max_iter=1000))
            model.fit(X[train], y[train])
            predictions[repeat, test] = model.predict_proba(X[test])[:, 1]
    aucs = [roc_auc_score(y, p) for p in predictions]
    # Report the average of repeated person-held-out AUC estimates.
    auc = float(np.mean(aucs))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
