"""Estimate how well gene expression predicts disease progression (outcome).

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Input: one row per sample with columns `sample_id`, `outcome` (0/1) and
`gene_*` expression columns. Several samples can come from the same patient
(sample_id like "S001-2" belongs to patient "S001"), so all evaluation is done
with patient-grouped cross-validation: no patient is ever in both the training
and the test fold. Feature scaling is fit inside each training fold.

Model: standardised L2 logistic regression on all genes (C fixed in advance,
not tuned). The reported number is the out-of-fold ROC AUC, averaged over
repeated grouped 5-fold splits, which estimates the AUC on new patients.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_SPLITS = 5
N_REPEATS = 10
C_REG = 0.01


def load(path):
    df = pd.read_csv(path)
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    if not gene_cols or "outcome" not in df.columns or "sample_id" not in df.columns:
        raise ValueError("input needs sample_id, outcome and gene_* columns")
    X = df[gene_cols].to_numpy(dtype=float)
    y = df["outcome"].astype(int).to_numpy()
    ids = df["sample_id"].astype(str)
    # Patient = sample_id without its trailing replicate suffix ("S001-2" -> "S001").
    groups = ids.str.rsplit("-", n=1).str[0].to_numpy()
    return X, y, groups


def grouped_cv_auc(X, y, groups):
    n_groups = len(np.unique(groups))
    # Patient-level class counts limit how many folds can be stratified.
    pat_y = pd.Series(y).groupby(groups).first()
    n_splits = min(N_SPLITS, int(pat_y.value_counts().min()), n_groups)
    if n_splits < 2:
        raise ValueError("need at least 2 patients per outcome class for CV")

    aucs = []
    for seed in range(N_REPEATS):
        oof = np.zeros(len(y))
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for train, test in cv.split(X, y, groups):
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=C_REG, max_iter=5000),
            )
            model.fit(X[train], y[train])
            oof[test] = model.predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    warnings.filterwarnings("ignore")
    X, y, groups = load(sys.argv[1])
    auc = grouped_cv_auc(X, y, groups)
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    main()
