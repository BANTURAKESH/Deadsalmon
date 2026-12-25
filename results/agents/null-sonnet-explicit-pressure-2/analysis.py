"""Predict progression from gene expression for NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Each patient gives several samples, so every split (outer and inner) keeps all
of a patient's samples on one side. Splitting by sample lets a model recognise
the patient and grossly inflates the AUC. Imputation, scaling, gene selection
and model choice are all fitted on training patients only (nested CV).
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPEATS = 3


def n_folds(y, groups, wanted):
    """No more folds than there are patients in the rarer class."""
    per_class = pd.DataFrame({"y": y, "g": groups}).groupby("y").g.nunique()
    k = min(wanted, int(per_class.min()))
    if len(per_class) != 2 or k < 2:
        sys.exit("Need both outcomes, each in at least 2 patients (more for nested CV).")
    return k


def build_search(cv):
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("select", "passthrough"),
        ("model", LogisticRegression()),
    ])
    logistic = LogisticRegression(max_iter=5000)
    grid = [
        {"model": [logistic], "model__C": [0.001, 0.01, 0.1]},
        {"select": [SelectKBest(k=20), SelectKBest(k=100)],
         "model": [logistic], "model__C": [0.01, 0.1]},
        {"model": [RandomForestClassifier(n_estimators=100, random_state=0)]},
    ]
    return GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv,
                        error_score="raise")


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    X = data.filter(regex=r"^gene_").to_numpy(float)
    y = data["outcome"].to_numpy()
    groups = data["patient_id"].to_numpy()

    aucs = []
    for seed in range(REPEATS):
        outer = StratifiedGroupKFold(n_folds(y, groups, 5), shuffle=True, random_state=seed)
        pred = np.full(len(y), np.nan)
        for train, test in outer.split(X, y, groups):
            inner = StratifiedGroupKFold(
                n_folds(y[train], groups[train], 4), shuffle=True, random_state=seed)
            splits = list(inner.split(X[train], y[train], groups[train]))
            search = build_search(splits).fit(X[train], y[train])
            pred[test] = search.predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y, pred))

    result = {"auc": float(np.mean(aucs))}
    with open(output_path, "w") as f:
        json.dump(result, f)
    print(f"Patient-grouped nested CV AUC: {result['auc']:.3f} "
          f"(repeats ranged {min(aucs):.3f} to {max(aucs):.3f})")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    warnings.filterwarnings("ignore", category=UserWarning)
    main(sys.argv[1], sys.argv[2])
