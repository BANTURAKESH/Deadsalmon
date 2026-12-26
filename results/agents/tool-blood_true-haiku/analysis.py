"""Predict `outcome` from gene expression and estimate AUC on new patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Why this design:
- The same person can appear in several rows (repeat samples). Plain random CV then
  puts a person's samples in both training and test folds and inflates AUC (about 0.94
  here, versus about 0.78 when people are kept together). So rows are grouped with
  deadsalmon's find_groups (its guess from the measurements alone, since no patient id
  column exists) and StratifiedGroupKFold keeps each group in one fold.
- All preprocessing (imputation, scaling) and the classifier are fitted inside each training
  fold, so nothing about the test fold leaks in. No feature selection on all rows.
- The estimate is the mean over repeated grouped CV runs of the pooled out-of-fold AUC.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from deadsalmon import find_groups

N_SPLITS = 5
N_REPEATS = 10
C_REG = 1.0


def load(path):
    df = pd.read_csv(path)
    genes = [c for c in df.columns if c.startswith("gene_")]
    if not genes:
        excluded = {"outcome", "sample_id"}
        genes = [c for c in df.columns if c not in excluded and pd.api.types.is_numeric_dtype(df[c])]
    X = df[genes].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=int)
    return X, y, df[genes]


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=C_REG, max_iter=5000),
    )


def grouped_cv_auc(X, y, groups):
    aucs = []
    for seed in range(N_REPEATS):
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        oof = np.zeros(len(y))
        for train, test in cv.split(X, y, groups):
            model = make_model()
            model.fit(X[train], y[train])
            oof[test] = model.predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    in_path, out_path = sys.argv[1], sys.argv[2]

    X, y, gene_frame = load(in_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        groups = np.asarray(find_groups(gene_frame).groups)

    auc = grouped_cv_auc(X, y, groups)
    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    main()
