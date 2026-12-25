"""Predict `outcome` from gene expression, for NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Patients give several samples, so every split (outer and inner) keeps all of a
patient's samples together. Model and settings are chosen inside each training
fold only (nested cross-validation). The AUC is the mean over repeated splits.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

N_REPEATS = 5


def build_search(inner_cv):
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("select", SelectKBest(f_classif)),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=5000)),
    ])
    grid = {"select__k": [20, 200, "all"], "model__C": [0.001, 0.01, 0.1]}
    return GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner_cv, error_score="raise")


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    genes = [c for c in data.columns if c.startswith("gene_")]
    X = data[genes].to_numpy(dtype=float)
    y = data["outcome"].to_numpy()
    groups = data["patient_id"].to_numpy()

    aucs = []
    for seed in range(N_REPEATS):
        outer = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        pred = np.full(len(y), np.nan)
        for train, test in outer.split(X, y, groups):
            inner = StratifiedGroupKFold(4, shuffle=True, random_state=seed)
            search = build_search(inner)
            search.fit(X[train], y[train], groups=groups[train])
            pred[test] = search.predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y, pred))

    with open(output_path, "w") as f:
        json.dump({"auc": round(float(np.mean(aucs)), 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
