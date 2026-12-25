"""Predict disease progression (outcome) from gene expression, and estimate AUC on new patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Design
- Samples from the same patient share one outcome and several samples come from each patient,
  so every split is made by patient_id (StratifiedGroupKFold). Random row-level splits would
  put one patient's samples in both train and test and inflate the AUC.
- Model: impute -> standardise -> keep the k genes with the highest ANOVA F-score -> L2 logistic
  regression. Feature selection is inside each training fold, so test patients never influence it.
- k is chosen by an inner patient-grouped CV on the training patients only (nested CV), so the
  reported AUC includes the cost of that tuning step.
- Reported AUC: pooled out-of-fold AUC over all patients, averaged over several random
  patient-level outer splits.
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
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

K_GRID = [5, 10, 20, 50]
C_REG = 0.1
OUTER_REPEATS = 5
MAX_FOLDS = 5
MIN_FOLDS = 2
SEED = 0


def make_model(k):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        SelectKBest(f_classif, k=k),
        LogisticRegression(C=C_REG, max_iter=5000),
    )


def n_splits_for(groups, y):
    """Number of folds limited by patients per class so every fold can be stratified."""
    per_class = pd.Series(y, index=groups).groupby(level=0).first().value_counts()
    return int(max(MIN_FOLDS, min(MAX_FOLDS, per_class.min())))


def grouped_splits(X, y, groups, seed):
    n = n_splits_for(groups, y)
    cv = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    return list(cv.split(X, y, groups))


def pick_k(X, y, groups, seed):
    """Choose k by inner patient-grouped CV on the training patients only."""
    best_k, best_auc = None, -np.inf
    k_values = [k for k in K_GRID if k <= X.shape[1]] or [X.shape[1]]
    splits = grouped_splits(X, y, groups, seed)
    for k in k_values:
        oof = np.full(len(y), np.nan)
        for tr, te in splits:
            m = make_model(k).fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
        auc = roc_auc_score(y, oof)
        if auc > best_auc:
            best_k, best_auc = k, auc
    return best_k


def nested_auc(X, y, groups):
    aucs = []
    for rep in range(OUTER_REPEATS):
        seed = SEED + rep
        oof = np.full(len(y), np.nan)
        for tr, te in grouped_splits(X, y, groups, seed):
            k = pick_k(X[tr], y[tr], groups[tr], seed + 1000)
            m = make_model(k).fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs))


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    genes = [c for c in df.columns if c.startswith("gene_")]
    if not genes:
        raise ValueError("no gene_ columns found")
    if "outcome" not in df.columns or "patient_id" not in df.columns:
        raise ValueError("input needs patient_id and outcome columns")

    X = df[genes].to_numpy(dtype=float)
    y = df["outcome"].to_numpy().astype(int)
    groups = df["patient_id"].to_numpy()
    if len(np.unique(y)) < 2:
        raise ValueError("outcome has only one class")

    auc = nested_auc(X, y, groups)
    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
