"""Predict `outcome` (genetic condition) from the protein features; estimate AUC on new mice.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Rows from the same mouse are repeated measurements, so a random row-level split leaks
information between train and test. The file has no mouse ID, so rows are grouped by a
measurement-similarity guess (deadsalmon.find_groups). The guess uses only the features,
never the outcome. Every CV fold keeps each group on one side of the split.

The reported AUC is the mean, over repeated StratifiedGroupKFold runs, of the pooled
out-of-fold AUC. The model is fixed in advance (no tuning on the outcome).
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from deadsalmon import find_groups

N_SPLITS = 5
SEEDS = (0, 1, 2)


def make_model():
    return HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=0
    )


def grouped_cv_auc(X, y, groups):
    n_groups = len(np.unique(groups))
    n_splits = min(N_SPLITS, n_groups)
    aucs = []
    for seed in SEEDS:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        oof = np.full(len(y), np.nan)
        for tr, te in cv.split(X, y, groups):
            model = make_model()
            model.fit(X[tr], y[tr])
            oof[te] = model.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs))


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    feature_cols = [c for c in df.columns if c.startswith("feature_")]
    X_df = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    X = X_df.to_numpy(dtype=float)
    y = df["outcome"].astype(int).to_numpy()

    # Grouping uses the measurements only.
    groups = find_groups(X_df).groups
    auc = grouped_cv_auc(X, y, np.asarray(groups))

    with open(out_path, "w") as fh:
        json.dump({"auc": auc}, fh)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    warnings.filterwarnings("ignore")
    main(sys.argv[1], sys.argv[2])
