"""Estimate how well pump sensor readings predict the degraded state.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Method
------
Readings from the same operating period are very similar to each other, and
neighbouring readings almost always share the same outcome. A random k-fold
split therefore lets the model see near-copies of its test rows and inflates
AUC (random 5-fold CV gives ~0.99 with a random forest). The file has no
timestamp or week column, so we approximate "new weeks of operation" by
grouped CV:

1. Standardise the sensors and link any two readings closer than GROUP_DIST
   (Euclidean, standardised units). Connected components are the groups.
2. Hold out whole groups with StratifiedGroupKFold (5 folds, 3 repeats).
3. Report the mean per-fold AUC (each fold is a set of unseen groups).

The model is a random forest, the best of the candidates compared under this
grouping. The estimate is sensitive to GROUP_DIST (a looser grouping inflates
AUC), so it should be read as an approximate, not exact, figure.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist, squareform
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

GROUP_DIST = 6.0   # readings closer than this (standardised units) share a group
N_SPLITS = 5
N_REPEATS = 3
RANDOM_STATE = 0


def load(path):
    df = pd.read_csv(path)
    if "outcome" not in df.columns:
        raise ValueError("input has no 'outcome' column")
    y = df["outcome"].astype(int).to_numpy()
    if not set(np.unique(y)) <= {0, 1}:
        raise ValueError("outcome must be 0/1")
    X = df.drop(columns="outcome").apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median())  # no missing values in the current file; guard anyway
    return X.to_numpy(dtype=float), y


def make_groups(X):
    Xs = StandardScaler().fit_transform(X)
    dist = squareform(pdist(Xs))
    n_comp, labels = connected_components(dist < GROUP_DIST, directed=False)
    return labels, n_comp


def grouped_auc(X, y, groups):
    fold_aucs = []
    for rep in range(N_REPEATS):
        cv = StratifiedGroupKFold(
            n_splits=min(N_SPLITS, len(np.unique(groups))),
            shuffle=True, random_state=rep,
        )
        for tr, te in cv.split(X, y, groups):
            if len(np.unique(y[te])) < 2:
                continue  # AUC undefined for a single-class fold
            model = RandomForestClassifier(
                n_estimators=300, min_samples_leaf=5, n_jobs=-1,
                random_state=RANDOM_STATE + rep,
            )
            model.fit(X[tr], y[tr])
            fold_aucs.append(roc_auc_score(y[te], model.predict_proba(X[te])[:, 1]))
    return float(np.mean(fold_aucs)), len(fold_aucs)


def main(in_path, out_path):
    X, y = load(in_path)
    groups, n_groups = make_groups(X)
    auc, n_folds = grouped_auc(X, y, groups)
    print(f"rows={len(y)} sensors={X.shape[1]} positives={y.mean():.3f} "
          f"groups={n_groups} scored_folds={n_folds} grouped_auc={auc:.4f}",
          file=sys.stderr)
    with open(out_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
