#!/usr/bin/env python3
"""Predict `outcome` from gene expression for NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

sample_id is <patient>-<visit>. All samples of a patient are kept in the same
fold, in both the outer (evaluation) and inner (model selection) loops, so the
AUC reflects performance on patients the model has never seen.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 0
REPEATS = 5


def load(path):
    df = pd.read_csv(path)
    genes = [c for c in df.columns if c.startswith("gene_")]
    # "S001-3" -> "S001"; an ID without "-" is treated as its own patient.
    groups = df["sample_id"].astype(str).str.rsplit("-", n=1).str[0].to_numpy()
    return df[genes].to_numpy(float), df["outcome"].to_numpy(int), groups


def search(inner_splits):
    pipe = Pipeline([("scale", StandardScaler()),
                     ("select", SelectKBest(f_classif)),
                     ("model", LogisticRegression())])
    ks = [20, 200, "all"]
    grid = [
        {"select__k": ks,
         "model": [LogisticRegression(C=c, max_iter=5000) for c in (0.001, 0.1)]},
        {"select__k": ks, "model": [SVC(C=1.0, gamma="scale")]},
    ]
    return GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner_splits)


def nested_cv_auc(X, y, groups):
    aucs = []
    for r in range(REPEATS):
        outer = StratifiedGroupKFold(5, shuffle=True, random_state=SEED + r)
        pred = np.zeros(len(y))
        for train, test in outer.split(X, y, groups):
            inner = StratifiedGroupKFold(4, shuffle=True, random_state=SEED + r)
            splits = list(inner.split(X[train], y[train], groups[train]))
            fit = search(splits).fit(X[train], y[train])
            # Raw scores differ in scale between model types, so map each
            # test score to its quantile among the training scores.
            ref = np.sort(fit.decision_function(X[train]))
            pred[test] = np.searchsorted(ref, fit.decision_function(X[test])) / len(ref)
        aucs.append(roc_auc_score(y, pred))
    return float(np.mean(aucs)), aucs


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    X, y, groups = load(sys.argv[1])
    auc, aucs = nested_cv_auc(X, y, groups)
    print(f"{len(y)} samples, {len(set(groups))} patients")
    print("AUC per repeat:", np.round(aucs, 3), "mean:", round(auc, 3))
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    main()
