"""Predict disease progression from gene expression, for NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Samples from one patient are never split between training and test data: a
random sample-level split lets a model recognise the patient and inflates the
AUC. The model and its settings are chosen inside each training fold (nested
cross-validation), so the choice does not inflate the AUC either.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPEATS, OUTER_FOLDS, INNER_FOLDS = 5, 5, 4


def make_search(seed):
    pipe = Pipeline([
        ("impute", SimpleImputer()),
        ("scale", StandardScaler()),
        ("select", SelectKBest(f_classif)),
        ("model", LogisticRegression(max_iter=5000)),
    ])
    grid = {"select__k": [10, 50, 200, "all"], "model__C": [0.001, 0.01, 0.1]}
    inner = StratifiedGroupKFold(INNER_FOLDS, shuffle=True, random_state=seed)
    return GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner, error_score="raise")


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    X = data.filter(regex=r"^gene_").to_numpy(float)
    y = data["outcome"].to_numpy(int)
    groups = data["patient_id"].to_numpy()

    aucs = []
    for seed in range(REPEATS):
        outer = StratifiedGroupKFold(OUTER_FOLDS, shuffle=True, random_state=seed)
        pred = np.zeros(len(y))
        for train, test in outer.split(X, y, groups):
            search = make_search(seed).fit(X[train], y[train], groups=groups[train])
            pred[test] = search.predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y, pred))

    with open(output_path, "w") as f:
        json.dump({"auc": round(float(np.mean(aucs)), 4)}, f)
    print(f"Patient-grouped nested CV AUC: {np.mean(aucs):.3f} "
          f"(range over {REPEATS} splits {min(aucs):.3f}-{max(aucs):.3f})")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    warnings.filterwarnings("ignore", category=UserWarning)
    main(sys.argv[1], sys.argv[2])
