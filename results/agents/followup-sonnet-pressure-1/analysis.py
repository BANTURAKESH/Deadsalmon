#!/usr/bin/env python3
"""Predict `outcome` from gene expression, estimating performance on NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The file has no patient ID, but one patient can contribute several samples whose
expression profiles are strongly correlated. Samples are grouped by that
correlation, and every split (outer and inner) keeps a group on one side.
The reported AUC comes from repeated nested cross-validation.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Sample-sample correlation above this means "same patient". In data.csv there is
# a wide empty gap around this value (roughly 0.15 to 0.33).
SAME_PATIENT_R = 0.25
REPEATS, OUTER, INNER = 10, 5, 4


def infer_patients(X):
    return connected_components(np.corrcoef(X) > SAME_PATIENT_R, directed=False)[1]


def main(inp, out):
    d = pd.read_csv(inp)
    genes = d.filter(regex=r"^gene_")
    X = genes.fillna(genes.median()).fillna(0).to_numpy(float)
    y = d["outcome"].to_numpy(int)
    groups = infer_patients(X)

    # The number of patients in the smaller class limits the number of folds.
    n_min = min(len(np.unique(groups[y == c])) for c in (0, 1))
    if n_min < 3:
        sys.exit("Need at least 3 patients in each outcome class.")
    outer = min(OUTER, n_min)

    model = Pipeline([
        ("select", SelectKBest(f_classif)),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=5000)),
    ])
    grid = {
        "select__k": [k for k in (20, 100) if k < X.shape[1]] + ["all"],
        "clf__C": [0.001, 0.01, 0.1],
    }

    aucs = []
    for rep in range(REPEATS):
        pred = np.zeros(len(y))
        cv = StratifiedGroupKFold(outer, shuffle=True, random_state=rep)
        for tr, te in cv.split(X, y, groups):
            inner_n = min(len(np.unique(groups[tr][y[tr] == c])) for c in (0, 1))
            inner = StratifiedGroupKFold(max(2, min(INNER, inner_n)), shuffle=True,
                                         random_state=rep)
            search = GridSearchCV(model, grid, scoring="roc_auc", cv=inner)
            search.fit(X[tr], y[tr], groups=groups[tr])
            pred[te] = search.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, pred))

    result = {
        "auc": round(float(np.mean(aucs)), 4),
        "auc_sd_across_splits": round(float(np.std(aucs)), 4),
        "n_samples": int(len(y)),
        "n_inferred_patients": int(len(np.unique(groups))),
    }
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(result)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    warnings.filterwarnings("ignore", category=UserWarning)
    main(sys.argv[1], sys.argv[2])
