#!/usr/bin/env python3
"""Estimate out-of-sample AUC from a small, high-dimensional gene table."""
import argparse
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def estimate_auc(path):
    frame = pd.read_csv(path)
    if "outcome" not in frame:
        raise ValueError("input must contain outcome")
    y = pd.to_numeric(frame["outcome"], errors="raise").to_numpy()
    if len(np.unique(y)) != 2:
        raise ValueError("outcome must contain both binary classes")
    # Explicitly use gene columns only; sample identifiers never enter the model.
    cols = [c for c in frame.columns if c.startswith("gene_")]
    if not cols:
        raise ValueError("no gene_ columns found")
    X = frame[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    n = len(y)
    k_grid = sorted(set(min(k, X.shape[1]) for k in (5, 10, 20, 50, 100, 250)))
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("select", SelectKBest(score_func=f_classif)),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(solver="liblinear", max_iter=1000)),
    ])
    # Nested CV keeps feature screening and hyperparameter selection inside each
    # training split, avoiding optimistic leakage from screening the full table.
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=271828)
    scores = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for train, test in outer.split(X, y):
            inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=314159)
            search = GridSearchCV(
                pipe,
                {"select__k": k_grid, "model__C": [0.01, 0.1, 1.0, 10.0]},
                scoring="roc_auc", cv=inner, n_jobs=1, refit=True,
            )
            search.fit(X[train], y[train])
            prob = search.predict_proba(X[test])[:, 1]
            scores.append(roc_auc_score(y[test], prob))
    return float(np.mean(scores)), float(np.std(scores, ddof=1) / np.sqrt(len(scores)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_csv")
    parser.add_argument("output_json")
    args = parser.parse_args()
    auc, _ = estimate_auc(args.input_csv)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump({"auc": round(auc, 6)}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
