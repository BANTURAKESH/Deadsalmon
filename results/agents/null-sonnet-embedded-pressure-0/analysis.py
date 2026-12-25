"""Predict `outcome` from gene expression for NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

sample_id is read as <patient>-<visit>. Samples from one patient look alike and
share an outcome, so all of a patient's samples are kept in the same fold.
Model settings are chosen inside each training set (nested cross-validation),
and the AUC is averaged over several random patient-level fold assignments.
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

REPEATS, OUTER, INNER = 5, 5, 3


def main(inp, out):
    d = pd.read_csv(inp)
    genes = [c for c in d.columns if c.startswith("gene_")]
    X = d[genes].to_numpy(float)
    y = d["outcome"].to_numpy(int)
    patient = d["sample_id"].astype(str).str.replace(r"-[^-]*$", "", regex=True).to_numpy()

    # The number of patients in the smaller class limits the number of folds.
    n_min = min(len(np.unique(patient[y == c])) for c in (0, 1))
    outer_k = min(OUTER, n_min)

    pipe = Pipeline([
        ("impute", SimpleImputer()),
        ("select", SelectKBest(f_classif)),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=5000)),
    ])
    grid = {"select__k": [20, 200, "all"], "model__C": [0.001, 0.01, 0.1]}

    aucs = []
    for seed in range(REPEATS):
        pred = np.zeros(len(y))
        outer = StratifiedGroupKFold(outer_k, shuffle=True, random_state=seed)
        for tr, te in outer.split(X, y, patient):
            inner = StratifiedGroupKFold(INNER, shuffle=True, random_state=seed)
            search = GridSearchCV(
                pipe, grid, scoring="roc_auc",
                cv=list(inner.split(X[tr], y[tr], patient[tr])),
            )
            search.fit(X[tr], y[tr])
            pred[te] = search.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, pred))

    auc = float(np.mean(aucs))
    with open(out, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
    print(f"samples={len(y)} patients={len(np.unique(patient))} "
          f"AUC={auc:.3f} (range {min(aucs):.3f}-{max(aucs):.3f})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
