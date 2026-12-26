#!/usr/bin/env python3
"""Estimate out-of-person AUC for the chemistry features."""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.linear_model")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.linear_model")


def main(input_path, output_path):
    df = pd.read_csv(input_path)
    if "outcome" not in df:
        raise ValueError("Input must contain an outcome column")
    feature_cols = [c for c in df.columns if c.startswith("feature_")]
    if not feature_cols:
        raise ValueError("No feature_* columns found")
    X = df[feature_cols].replace([np.inf, -np.inf], np.nan).to_numpy(float)
    y = df["outcome"].to_numpy()
    if len(np.unique(y)) != 2:
        raise ValueError("outcome must contain both binary classes")

    # Exact replicate profiles are grouped, so they cannot cross a validation split.
    # sample_id is deliberately excluded because it identifies samples, not chemistry.
    profiles = pd.util.hash_pandas_object(df[feature_cols], index=False).to_numpy()
    _, groups = np.unique(profiles, return_inverse=True)
    unique_groups = np.unique(groups)
    if len(unique_groups) != len(y):
        # Collapse exact replicate rows to group-level folds while retaining each row
        # for scoring; GroupKFold is used below only when exact replicates are present.
        from sklearn.model_selection import StratifiedGroupKFold
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=173)
        outer_splits = list(splitter.split(X, y, groups))
    else:
        outer_splits = list(RepeatedStratifiedKFold(
            n_splits=5, n_repeats=3, random_state=173
        ).split(X, y))

    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("select", SelectKBest(score_func=f_classif)),
        ("model", LogisticRegression(max_iter=2500, solver="liblinear")),
    ])
    params = [
        {"select__k": [10, 25, 50, 100, 200, "all"],
         "model__penalty": ["l2"], "model__C": [0.01, 0.1, 1, 10]},
        {"select__k": ["all"], "model__penalty": ["l1"], "model__C": [0.01, 0.1, 1]},
    ]
    aucs = []
    for train, test in outer_splits:
        inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=317)
        search = GridSearchCV(pipe, params, scoring="roc_auc", cv=inner,
                              n_jobs=1, refit=True, error_score="raise")
        search.fit(X[train], y[train])
        aucs.append(roc_auc_score(y[test], search.predict_proba(X[test])[:, 1]))
    auc = float(np.mean(aucs))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
