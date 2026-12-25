"""Predict `outcome` from gene expression and estimate AUC on NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

A patient can have several samples, and samples from one patient look alike, so
every split (outer evaluation and inner tuning) keeps each patient on one side.
Scaling, gene selection and tuning are fitted on training patients only.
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


def main(inp, out):
    data = pd.read_csv(inp)
    genes = [c for c in data.columns if c.startswith("gene_")]
    X = data[genes].to_numpy(float)
    y = data["outcome"].to_numpy(int)
    groups = data["patient_id"].astype(str).to_numpy()

    pipe = Pipeline([
        ("impute", SimpleImputer(keep_empty_features=True)),
        ("select", SelectKBest(f_classif)),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=5000)),
    ])
    ks = [k for k in (20, 200) if k < len(genes)] + ["all"]
    grid = {"select__k": ks, "model__C": [0.0003, 0.003, 0.03]}

    aucs = []
    for seed in range(N_REPEATS):
        outer = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        pred = np.zeros(len(y))
        for train, test in outer.split(X, y, groups):
            inner = StratifiedGroupKFold(4, shuffle=True, random_state=seed)
            search = GridSearchCV(pipe, grid, scoring="roc_auc", error_score="raise",
                                  cv=list(inner.split(X[train], y[train], groups[train])))
            search.fit(X[train], y[train])
            pred[test] = search.predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y, pred))

    with open(out, "w") as f:
        json.dump({"auc": round(float(np.mean(aucs)), 4)}, f)
    print("AUC per repeat:", np.round(aucs, 3), "mean:", round(float(np.mean(aucs)), 3))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
