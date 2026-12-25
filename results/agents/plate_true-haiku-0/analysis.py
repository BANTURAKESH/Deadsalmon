"""Estimate how well gene expression predicts `outcome` in new patients.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Design
------
* sample_id is "<plate>-<well>" (e.g. "P1-F01"). Outcome is strongly tied to
  plate in the training data (P1/P3 mostly 0, P2/P4 mostly 1), and ~280 genes
  differ by plate. A model that uses raw expression therefore mostly learns the
  plate, which reaches ~0.85 in random CV but drops below 0.5 when a whole plate
  is held out. That number does not describe new patients.
* Batch correction: each gene is centred within its plate. This uses no outcome
  labels, so it can be applied to any new file.
* Evaluation: leave-one-plate-out. For each plate, train on the other plates and
  compute AUC on the held-out plate only, then average the per-plate AUCs. Within-
  plate AUC is not affected by a constant per-plate score offset, so it isolates
  the within-batch signal that should transfer to new patients.
* If the file has a single plate (or the held-out plate has one class), fall back
  to repeated stratified 5-fold CV on the centred data.
* Model: standardised L2 logistic regression with a small C (strong shrinkage;
  C values 0.0003-0.1 gave similar results).

Writes {"auc": <float>} to OUTPUT.json. Diagnostics go to stdout.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

C_REG = 0.001


def load(path):
    df = pd.read_csv(path)
    genes = [c for c in df.columns if c.startswith("gene_")]
    X = df[genes].astype(float)
    X = X.fillna(X.mean())
    y = df["outcome"].astype(int).values
    if "sample_id" in df.columns:
        plate = df["sample_id"].astype(str).str.split("-").str[0].values
    else:
        plate = np.array(["all"] * len(df))
    return X.values, y, plate


def center_within_plate(X, plate):
    Xc = X.copy()
    for p in np.unique(plate):
        m = plate == p
        Xc[m] = X[m] - X[m].mean(axis=0)
    return Xc


def fit_predict(Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr)
    model = LogisticRegression(C=C_REG, max_iter=5000)
    model.fit(sc.transform(Xtr), ytr)
    return model.decision_function(sc.transform(Xte))


def estimate_auc(X, y, plate):
    Xc = center_within_plate(X, plate)
    plates = np.unique(plate)
    per_plate = {}
    if len(plates) > 1:
        for p in plates:
            te = plate == p
            tr = ~te
            if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
                continue
            s = fit_predict(Xc[tr], y[tr], Xc[te])
            per_plate[str(p)] = float(roc_auc_score(y[te], s))
    if per_plate:
        print("leave-one-plate-out AUC per plate:", {k: round(v, 3) for k, v in per_plate.items()})
        return float(np.mean(list(per_plate.values())))

    # Fallback: repeated stratified CV on the centred data.
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=0)
    aucs = []
    for tr, te in rskf.split(Xc, y):
        s = fit_predict(Xc[tr], y[tr], Xc[te])
        aucs.append(roc_auc_score(y[te], s))
    print("repeated stratified CV AUC (single-plate fallback)")
    return float(np.mean(aucs))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    X, y, plate = load(sys.argv[1])
    auc = estimate_auc(X, y, plate)
    print(f"estimated AUC: {auc:.4f}")
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    main()
