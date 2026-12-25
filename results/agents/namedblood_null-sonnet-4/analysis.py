"""Estimate the AUC for predicting `outcome` from gene expression in NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Patients contribute several samples, and samples from one person look alike. A
random split over samples lets a model recognise the person and recall their
label, so every split here (outer and inner) keeps each patient on one side.
Scaling, gene selection and model choice are all fitted on training data only.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPEATS = 5


def folds(y, groups, k, seed):
    cv = StratifiedGroupKFold(k, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y, groups))


def main(inp, out):
    data = pd.read_csv(inp, dtype={"patient_id": str})
    X = data.filter(regex=r"^gene_").to_numpy(float)
    y = data["outcome"].to_numpy(int)
    groups = data["patient_id"].to_numpy(str)
    # Each patient counts once, however many samples they gave.
    weight = 1 / data.groupby("patient_id")["patient_id"].transform("size").to_numpy()

    per_class = min(len(np.unique(groups[y == c])) for c in (0, 1))
    k = min(5, per_class)
    if k < 3:
        raise SystemExit("Need at least 3 patients in each outcome class.")

    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("select", SelectKBest()),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=5000)),
    ])
    grid = {"select__k": [min(20, X.shape[1]), min(200, X.shape[1]), "all"],
            "model__C": [0.001, 0.01, 0.1]}

    aucs = []
    for seed in range(REPEATS):
        pred = np.zeros(len(y))
        for train, test in folds(y, groups, k, seed):
            inner = folds(y[train], groups[train], min(4, k - 1), seed)
            search = GridSearchCV(pipe, grid, cv=inner, scoring="neg_log_loss")
            search.fit(X[train], y[train])
            pred[test] = search.predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y, pred, sample_weight=weight))

    with open(out, "w") as f:
        json.dump({"auc": round(float(np.mean(aucs)), 3)}, f)
    print(f"patient-grouped AUC by repeat: {np.round(aucs, 3)}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
