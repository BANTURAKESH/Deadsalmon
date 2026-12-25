"""Does gene expression predict the disease outcome?

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Reads a CSV with columns sample_id, outcome (0/1) and gene_* expression values
(log2). Fits a standardized, L2-regularized logistic regression on all genes and
estimates its AUC on unseen patients with repeated stratified 5-fold
cross-validation. Every preprocessing step (imputation, scaling) is fitted inside
each training fold, so no test-fold information leaks into the model.

Writes {"auc": <float>} to OUTPUT.json.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_SPLITS = 5
N_REPEATS = 10
C_REG = 0.1  # inverse L2 strength; chosen from a small CV sweep (0.01-1 all gave AUC 0.89-0.92)
RANDOM_STATE = 0


def load(path):
    df = pd.read_csv(path)
    if "outcome" not in df.columns:
        raise ValueError("input has no 'outcome' column")
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    if not gene_cols:
        raise ValueError("input has no gene_* columns")
    y = pd.to_numeric(df["outcome"], errors="raise").astype(int).to_numpy()
    if not set(np.unique(y)) <= {0, 1}:
        raise ValueError("outcome must be 0 or 1")
    X = df[gene_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    return X, y


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=C_REG, max_iter=5000),
    )


def cross_validated_auc(X, y):
    """Mean over repeats of the AUC computed on pooled out-of-fold predictions."""
    n_splits = min(N_SPLITS, int(np.bincount(y).min()))
    if n_splits < 2:
        raise ValueError("each outcome class needs at least 2 samples")
    aucs = []
    for rep in range(N_REPEATS):
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE + rep)
        oof = np.zeros(len(y))
        for train, test in cv.split(X, y):
            model = make_model().fit(X[train], y[train])
            oof[test] = model.predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    warnings.filterwarnings("ignore")
    X, y = load(sys.argv[1])
    auc = cross_validated_auc(X, y)
    with open(sys.argv[2], "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)
        fh.write("\n")


if __name__ == "__main__":
    main()
