"""Predict `outcome` from voice-recording features and estimate AUC on new patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Approach
- Rows from the same person are not identified by any column, so groups are inferred from the
  measurements with deadsalmon.find_groups (label-free). Cross-validation keeps each group in one fold,
  so the estimate reflects new individuals rather than repeat recordings of known ones.
- Model: random forest on the raw features (no feature selection or scaling fitted outside the CV loop).
- AUC: out-of-fold predictions from 5-fold stratified group CV, repeated with 3 shuffles;
  the reported number is the mean of the three pooled out-of-fold AUCs.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from deadsalmon import find_groups
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore")

N_SPLITS = 5
N_REPEATS = 3
SEED = 0


def load(path):
    df = pd.read_csv(path)
    y = df["outcome"].to_numpy().astype(int)
    feature_cols = [c for c in df.columns if c not in ("sample_id", "outcome")]
    X = df[feature_cols].to_numpy(dtype=float)
    X = np.where(np.isfinite(X), X, np.nan)
    col_median = np.nanmedian(X, axis=0)
    col_median = np.where(np.isfinite(col_median), col_median, 0.0)
    X = np.where(np.isnan(X), col_median, X)
    return X, y


def grouped_oof_auc(X, y, groups):
    aucs = []
    for rep in range(N_REPEATS):
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED + rep)
        oof = np.zeros(len(y))
        for tr, te in cv.split(X, y, groups):
            model = RandomForestClassifier(n_estimators=300, random_state=SEED + rep, n_jobs=-1)
            model.fit(X[tr], y[tr])
            oof[te] = model.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    in_path, out_path = sys.argv[1], sys.argv[2]
    X, y = load(in_path)
    groups = find_groups(X).groups
    auc = grouped_oof_auc(X, y, groups)
    with open(out_path, "w") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    main()
