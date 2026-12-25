"""Estimate how well gene expression predicts `outcome` in new patients.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Method
------
* Plate is parsed from `sample_id` (the part before the first '-', e.g. "P2" in
  "P2-F05"). In this dataset outcome is strongly confounded with plate
  (P1/P3 are mostly outcome 0, P2/P4 mostly outcome 1), and plate shifts many
  genes. A plain gene classifier therefore just learns the plate, so it is
  scored as if it were gene biology.
* To avoid this, every cross-validation fold removes per-plate gene means,
  estimated from the TRAINING samples only, from both training and test
  samples. Only gene values and plate labels are used for this step, never the
  outcome, so there is no leakage.
* A standardised, strongly regularised logistic regression is then fit on the
  adjusted genes. The reported AUC is the mean out-of-fold ROC AUC over
  repeated stratified 5-fold CV (stratified on plate x outcome).

Output: {"auc": <float>}
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

N_REPEATS = 10
C_REG = 0.01


def load(path):
    df = pd.read_csv(path)
    y = df["outcome"].to_numpy().astype(int)
    genes = [c for c in df.columns if c.startswith("gene_")]
    X = df[genes].to_numpy(dtype=float)
    if "sample_id" in df.columns:
        plate = df["sample_id"].astype(str).str.split("-").str[0].to_numpy()
    else:
        plate = np.array(["all"] * len(df))
    return X, y, plate


def fit_predict(X_tr, y_tr, p_tr, X_te, p_te):
    # Per-plate centring using training-fold means only (no outcome used).
    # Note: plate means also absorb the outcome composition of each plate, so
    # this removes some true signal too; it is conservative by design.
    overall = X_tr.mean(axis=0)
    plate_mean = {}
    for k in np.unique(p_tr):
        plate_mean[k] = X_tr[p_tr == k].mean(axis=0)
    A_tr = X_tr - np.vstack([plate_mean[k] for k in p_tr])
    # Test plates unseen in training fall back to the overall training mean.
    A_te = X_te - np.vstack([plate_mean.get(k, overall) for k in p_te])
    mu = A_tr.mean(axis=0)
    sd = A_tr.std(axis=0)
    sd[sd == 0] = 1.0
    A_tr = (A_tr - mu) / sd
    A_te = (A_te - mu) / sd
    clf = LogisticRegression(C=C_REG, max_iter=5000)
    clf.fit(A_tr, y_tr)
    return clf.predict_proba(A_te)[:, 1]


def adjusted_cv_auc(X, y, plate):
    # Stratify on plate x outcome so every fold holds a mix of both.
    strata = pd.Series(plate).astype(str) + "_" + pd.Series(y).astype(str)
    _, strata_codes = np.unique(strata.to_numpy(), return_inverse=True)
    # Folds need >= 5 members per stratum; fall back to outcome-only otherwise.
    counts = np.bincount(strata_codes)
    strat = strata_codes if counts.min() >= 5 else y
    aucs = []
    for seed in range(N_REPEATS):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        oof = np.zeros(len(y))
        for tr, te in skf.split(X, strat):
            oof[te] = fit_predict(X[tr], y[tr], plate[tr], X[te], plate[te])
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    X, y, plate = load(sys.argv[1])
    auc = adjusted_cv_auc(X, y, plate)
    with open(sys.argv[2], "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    main()
