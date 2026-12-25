#!/usr/bin/env python3
"""Estimate out-of-person AUC from blood chemistry features.

Usage: python3 analysis.py INPUT.csv OUTPUT.json
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main(input_path, output_path):
    df = pd.read_csv(input_path)
    y = df["outcome"].to_numpy(dtype=int)
    groups = df["person_id"].to_numpy() if "person_id" in df else np.arange(len(df))
    cols = [c for c in df.columns if c.startswith("feature_")]
    if not cols:
        raise ValueError("No feature_* columns found")
    X = df[cols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)

    # All preprocessing and feature selection are fitted only on training people.
    # Repeated grouped outer folds reduce dependence on a single split; inner
    # grouped CV chooses a modest feature count and regularization strength.
    n_groups = len(np.unique(groups))
    folds = min(5, n_groups)
    if folds < 2 or len(np.unique(y)) != 2:
        raise ValueError("Need at least two people and both outcome classes")
    k_grid = [k for k in (5, 10, 20, 40) if k <= X.shape[1]]
    if not k_grid:
        k_grid = [X.shape[1]]
    c_grid = (0.1, 1.0, 10.0)
    repeats = 3
    repeat_aucs = []

    for repeat in range(repeats):
        outer = StratifiedGroupKFold(n_splits=folds, shuffle=True,
                                     random_state=2026 + repeat)
        pred = np.full(len(y), np.nan)
        for train, test in outer.split(X, y, groups):
            inner_groups = groups[train]
            inner_folds = min(3, len(np.unique(inner_groups)))
            best_score, best_params = -np.inf, (k_grid[0], c_grid[0])
            if inner_folds >= 2:
                inner = StratifiedGroupKFold(n_splits=inner_folds, shuffle=True,
                                             random_state=3300 + repeat)
                splits = list(inner.split(X[train], y[train], inner_groups))
                for k in k_grid:
                    for c in c_grid:
                        scores = []
                        for it, iv in splits:
                            kk = min(k, X.shape[1])
                            model = make_pipeline(
                                SimpleImputer(strategy="median"),
                                SelectKBest(f_classif, k=kk),
                                StandardScaler(),
                                LogisticRegression(C=c, max_iter=1500,
                                                   solver="liblinear", random_state=0),
                            )
                            model.fit(X[train][it], y[train][it])
                            scores.append(roc_auc_score(
                                y[train][iv], model.predict_proba(X[train][iv])[:, 1]))
                        score = float(np.mean(scores))
                        if score > best_score:
                            best_score, best_params = score, (k, c)
            k, c = best_params
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                SelectKBest(f_classif, k=min(k, X.shape[1])),
                StandardScaler(),
                LogisticRegression(C=c, max_iter=1500, solver="liblinear", random_state=0),
            )
            model.fit(X[train], y[train])
            pred[test] = model.predict_proba(X[test])[:, 1]
        repeat_aucs.append(float(roc_auc_score(y, pred)))

    auc = float(np.mean(repeat_aucs))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"auc": round(auc, 6)}, f)
        f.write("\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
