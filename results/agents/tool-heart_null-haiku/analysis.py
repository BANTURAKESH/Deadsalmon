"""Estimate how well ECG features predict `outcome` on new patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Approach
- Rows that look like repeat recordings of one person are grouped with
  deadsalmon.find_groups (a guess from the features alone). Cross-validation
  keeps every group in one fold, so a person's recordings never sit in both
  training and test data.
- Imputation and the model are inside the pipeline, so they are fit only on
  training folds. No feature selection is done on all rows.
- Model: random forest with fixed, untuned settings.
- The reported AUC is the mean over repeated grouped 5-fold CVs of the
  out-of-fold AUC (each repeat re-randomizes the group-to-fold assignment).
"""

import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

from deadsalmon import find_groups

N_REPEATS = 5
N_FOLDS = 5


def row_groups(X):
    """One group id per row. Falls back to one group per row if the guess fails."""
    try:
        g = np.asarray(find_groups(X).groups)
        if g.shape[0] == X.shape[0]:
            return g
    except Exception:
        pass
    return np.arange(X.shape[0])


def make_model(seed):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=3,
            max_features="sqrt",
            n_jobs=-1,
            random_state=seed,
        ),
    )


def grouped_cv_auc(X, y, groups):
    aucs = []
    for rep in range(N_REPEATS):
        cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=rep)
        oof = np.full(len(y), np.nan)
        for tr, te in cv.split(X, y, groups):
            model = make_model(rep)
            model.fit(X[tr], y[tr])
            oof[te] = model.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs))


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    feature_cols = [c for c in df.columns if c.startswith("feature_")]
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=int)

    groups = row_groups(df[feature_cols].apply(pd.to_numeric, errors="coerce"))
    auc = grouped_cv_auc(X, y, groups)

    with open(out_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
