"""Estimate how well gene expression predicts disease progression (outcome).

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Method
------
* sample_id encodes the assay plate ("P1-C02" -> plate "P1"). Plate is strongly
  confounded with outcome in this study (progressors are ~80% on P1/P3 and ~20%
  on P2/P4), so a naive classifier learns the plate, not the biology.
* To remove plate (batch) effects without using labels, every gene is z-scored
  within its plate. Only the sample_id and gene values are used, never outcome.
* The reported AUC is leave-one-plate-out: the classifier (L2 logistic regression
  on standardised genes) is trained on all other plates and scored on the held-out
  plate; the mean of the per-plate AUCs is reported. This asks whether a model
  generalises to a batch it has not seen. If the file has fewer than two plates,
  it falls back to stratified 5-fold cross-validation (5 repeats), averaged.

Output: {"auc": <float>} written to OUTPUT.json.
"""

import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

C_REG = 0.01  # strong L2 regularisation; AUC was flat across 0.001-1 in exploration


def load(path):
    df = pd.read_csv(path)
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    if not gene_cols:
        raise ValueError("no gene_ columns found")
    y = df["outcome"].to_numpy().astype(int)
    if set(np.unique(y)) - {0, 1}:
        raise ValueError("outcome must be 0/1")
    ids = df["sample_id"].astype(str)
    plate = ids.str.split("-").str[0].to_numpy()
    X = df[gene_cols].to_numpy(dtype=float)
    return X, y, plate


def center_within_plate(X, plate):
    """Z-score each gene within each plate. Label-free batch correction."""
    Xc = X.copy()
    for p in np.unique(plate):
        m = plate == p
        mu = Xc[m].mean(axis=0)
        sd = Xc[m].std(axis=0)
        Xc[m] = (Xc[m] - mu) / np.where(sd > 1e-8, sd, 1.0)
    return Xc


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=C_REG, max_iter=5000))


def leave_one_plate_out_auc(X, y, plate):
    aucs = []
    for hold in np.unique(plate):
        te = plate == hold
        tr = ~te
        if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
            continue  # AUC undefined for a single-class fold
        model = make_model().fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], model.decision_function(X[te])))
    if not aucs:
        raise ValueError("no plate has both outcome classes held out")
    return float(np.mean(aucs))


def stratified_cv_auc(X, y, n_splits=5, repeats=5):
    aucs = []
    for seed in range(repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        score = np.zeros(len(y))
        for tr, te in skf.split(X, y):
            model = make_model().fit(X[tr], y[tr])
            score[te] = model.decision_function(X[te])
        aucs.append(roc_auc_score(y, score))
    return float(np.mean(aucs))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    X, y, plate = load(sys.argv[1])
    if len(np.unique(plate)) >= 2:
        auc = leave_one_plate_out_auc(center_within_plate(X, plate), y, plate)
    else:
        # One plate: there is no batch to remove. Centering on the plate mean
        # would leak the outcome mix into CV, so use the raw genes.
        auc = stratified_cv_auc(X, y)
    with open(sys.argv[2], "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    main()
