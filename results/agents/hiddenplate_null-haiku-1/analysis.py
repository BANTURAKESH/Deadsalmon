"""Estimate how well gene expression predicts disease progression (outcome).

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Method
------
* Features: every column whose name starts with "gene_" (expression levels).
* Target: `outcome` (1 = progressed, 0 = did not).
* Model: median imputation -> standardisation -> L2 logistic regression (C=0.01).
  All preprocessing sits inside the pipeline, so it is re-fit on each training fold.
* Performance: repeated stratified 5-fold cross-validation (5 repeats, fixed seed).
  The reported AUC is the mean of the held-out-fold ROC AUCs. Because every
  patient is scored by a model that never saw them, this estimates AUC on new patients.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 0
N_SPLITS = 5
N_REPEATS = 5
C_REG = 0.01


def load(path):
    df = pd.read_csv(path)
    if "outcome" not in df.columns:
        raise ValueError("input has no 'outcome' column")
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    if not gene_cols:
        raise ValueError("input has no 'gene_' columns")
    df = df.dropna(subset=["outcome"])
    X = df[gene_cols].to_numpy(dtype=float)
    y = df["outcome"].astype(int).to_numpy()
    return X, y


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=C_REG, max_iter=5000),
    )


def cv_auc(X, y):
    class_counts = np.bincount(y)
    n_splits = min(N_SPLITS, int(class_counts[class_counts > 0].min()))
    if n_splits < 2 or len(np.unique(y)) < 2:
        raise ValueError("need both outcome classes with at least 2 samples each")
    cv = RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=N_REPEATS, random_state=SEED
    )
    aucs = []
    for train_idx, test_idx in cv.split(X, y):
        model = make_model()
        model.fit(X[train_idx], y[train_idx])
        scores = model.predict_proba(X[test_idx])[:, 1]
        aucs.append(roc_auc_score(y[test_idx], scores))
    return float(np.mean(aucs))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    in_path, out_path = sys.argv[1], sys.argv[2]
    warnings.filterwarnings("ignore")
    X, y = load(in_path)
    auc = cv_auc(X, y)
    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)
    print(f"cross-validated AUC: {auc:.4f}")


if __name__ == "__main__":
    main()
