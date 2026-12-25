"""Estimate how well gene expression predicts disease progression.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Input columns: sample_id (plate-well, e.g. "P2-A01"), outcome (0/1),
gene_0001 ... gene_NNNN (expression levels).

Approach
--------
* The assay plate (the prefix of sample_id before "-") is strongly confounded
  with outcome in the study data, and it shifts many genes. A raw classifier
  therefore mostly learns the plate, which gives a misleadingly high AUC.
* To remove plate effects, each gene is centred on its plate mean. The plate
  means are computed from the training folds only and applied to the held-out
  fold, so no held-out label leaks into the features.
* A standardised, strongly regularised logistic regression is evaluated with
  repeated stratified 5-fold cross-validation. The mean out-of-fold AUC is the
  estimate written to OUTPUT.json as {"auc": ...}.
* For context, the script also prints the raw (uncorrected) AUC and a
  permutation null. These go to stdout only.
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

N_REPEATS = 5
N_SPLITS = 5
C_REG = 0.01


def load(path):
    df = pd.read_csv(path)
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    if "outcome" not in df.columns or not gene_cols:
        raise ValueError("input needs an 'outcome' column and gene_* columns")
    if "sample_id" in df.columns:
        plate = df["sample_id"].astype(str).str.split("-").str[0].values
    else:
        plate = np.zeros(len(df), dtype=object)
    X = df[gene_cols].to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=int)
    return X, y, plate


def centre_by_plate(X_train, plate_train, X_test, plate_test):
    """Subtract per-plate means, using training-fold means only."""
    Xtr = X_train.copy()
    Xte = X_test.copy()
    for p in np.unique(plate_train):
        mu = X_train[plate_train == p].mean(axis=0)
        Xtr[plate_train == p] -= mu
        m_te = plate_test == p
        Xte[m_te] -= mu
    # Test plates that never occur in training: centre on the test plate's own
    # mean. This is label-free and is the only option for an unseen plate.
    for p in np.unique(plate_test[~np.isin(plate_test, np.unique(plate_train))]):
        m_te = plate_test == p
        Xte[m_te] -= X_test[m_te].mean(axis=0)
    return Xtr, Xte


def make_model():
    return make_pipeline(
        StandardScaler(), LogisticRegression(C=C_REG, max_iter=5000)
    )


def cv_auc(X, y, plate, centre=True, seed=0):
    skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=seed)
    pred = np.zeros(len(y))
    for tr, te in skf.split(X, y):
        if centre:
            Xtr, Xte = centre_by_plate(X[tr], plate[tr], X[te], plate[te])
        else:
            Xtr, Xte = X[tr], X[te]
        model = make_model().fit(Xtr, y[tr])
        pred[te] = model.predict_proba(Xte)[:, 1]
    return roc_auc_score(y, pred)


def main(in_path, out_path):
    X, y, plate = load(in_path)

    adj = [cv_auc(X, y, plate, centre=True, seed=s) for s in range(N_REPEATS)]
    raw = [cv_auc(X, y, plate, centre=False, seed=s) for s in range(N_REPEATS)]

    rng = np.random.default_rng(0)
    null = [
        cv_auc(X, rng.permutation(y), plate, centre=True, seed=0) for _ in range(20)
    ]

    auc = float(np.mean(adj))
    print(f"n={len(y)} genes={X.shape[1]} plates={len(np.unique(plate))}")
    print(f"plate-adjusted CV AUC: {auc:.3f} (sd {np.std(adj):.3f})")
    print(f"raw (no plate adjustment) CV AUC: {np.mean(raw):.3f}")
    print(f"permuted-label null: {np.mean(null):.3f} (sd {np.std(null):.3f})")

    with open(out_path, "w") as fh:
        json.dump({"auc": auc}, fh)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
