"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC for predicting `outcome` from gene expression in NEW patients.

* Patients contribute several samples, so every split (outer and inner) keeps all
  samples of a patient on the same side. Otherwise the model can recognise the
  person instead of the disease.
* Scaling, gene selection and the choice of model are all fitted inside the
  training folds only (nested cross-validation).
* The AUC is averaged over several random fold assignments to reduce noise.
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

N_REPEATS = 10


def load(path):
    d = pd.read_csv(path)
    genes = [c for c in d.columns if c.startswith("gene_")]
    X = d[genes].to_numpy(dtype=float)
    y = d["outcome"].to_numpy(dtype=int)
    groups = d["patient_id"].astype(str).to_numpy()
    return X, y, groups


def n_folds(y, groups, wanted):
    """No more folds than there are patients in the rarer class."""
    smallest = min(len(np.unique(groups[y == c])) for c in (0, 1))
    return max(2, min(wanted, smallest))


def fit_model(X, y, groups, seed):
    """Logistic regression; number of genes and penalty chosen by inner grouped CV."""
    pipe = Pipeline([
        ("select", SelectKBest(f_classif)),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=5000)),
    ])
    grid = {
        "select__k": sorted({min(k, X.shape[1]) for k in (20, 200, X.shape[1])}),
        "clf__C": [0.001, 0.01, 0.1],
    }
    inner = StratifiedGroupKFold(n_folds(y, groups, 4), shuffle=True, random_state=seed)
    splits = list(inner.split(X, y, groups))
    search = GridSearchCV(pipe, grid, cv=splits, scoring="roc_auc", error_score="raise")
    return search.fit(X, y)


def cv_auc(X, y, groups, seed):
    outer = StratifiedGroupKFold(n_folds(y, groups, 5), shuffle=True, random_state=seed)
    pred = np.zeros(len(y))
    for train, test in outer.split(X, y, groups):
        model = fit_model(X[train], y[train], groups[train], seed)
        pred[test] = model.predict_proba(X[test])[:, 1]
    return roc_auc_score(y, pred)


def main(in_path, out_path):
    X, y, groups = load(in_path)
    # Genes with missing values are filled with 0 only if the whole column is empty;
    # otherwise with the column median (uses no outcome information).
    if np.isnan(X).any():
        med = pd.DataFrame(X).median().fillna(0).to_numpy()
        X = np.where(np.isnan(X), med, X)
    aucs = [cv_auc(X, y, groups, seed) for seed in range(N_REPEATS)]
    auc = float(np.mean(aucs))
    print(f"patients={len(np.unique(groups))} samples={len(y)}")
    print(f"AUC={auc:.3f} (range over fold assignments {min(aucs):.3f}-{max(aucs):.3f})")
    with open(out_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
