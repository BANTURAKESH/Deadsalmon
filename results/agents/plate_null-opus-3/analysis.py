"""Plate-adjusted AUC for predicting `outcome` from gene expression.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Outcome can be unevenly spread over assay plates, so a model may score well by
recognising the plate. To prevent that:
  * training: genes and outcome are both centred within plate, so the model can
    only learn gene/outcome association that exists inside plates;
  * testing: each plate is held out whole (new patients on a new plate);
  * scoring: AUC compares progressors with non-progressors of the SAME held-out
    plate only, pooled over plates by number of such pairs.
The classifier is fixed in advance (nothing is tuned on the data): the average of
a ridge model on all genes and a score from the TOP_K genes picked in training.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

TOP_K = 20


def centre(a, plate):
    a = a.astype(float).copy()
    for k in np.unique(plate):
        a[plate == k] -= a[plate == k].mean(axis=0)
    return a


def fit(X, y, plate):
    """Return per-gene weights for the ridge and top-k parts."""
    Xc, yc = centre(X, plate), centre(y, plate)
    sd = Xc.std(axis=0)
    sd[sd == 0] = np.inf
    Z = Xc / sd
    # Dual ridge, penalty = number of genes (heavy shrinkage).
    ridge = Z.T @ np.linalg.solve(Z @ Z.T + Z.shape[1] * np.eye(len(Z)), yc)
    r = Z.T @ yc
    top = np.zeros_like(r)
    keep = np.argsort(-np.abs(r))[:TOP_K]
    top[keep] = r[keep]
    return ridge / sd, top / sd


def auc_pairs(y, s):
    """Correctly ordered progressor/non-progressor pairs, and all such pairs."""
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    return rankdata(s)[y == 1].sum() - n1 * (n1 + 1) / 2, n1 * n0


def zscore(v):
    return (v - v.mean()) / (v.std() + 1e-12)


def evaluate(X, y, plate):
    """Leave-one-plate-out AUC for (ensemble, ridge, top-k), and per plate."""
    wins, pairs, per_plate = np.zeros(3), 0, {}
    for k in np.unique(plate):
        te = plate == k
        if len(np.unique(y[te])) < 2:
            continue  # no within-plate comparison possible
        a, b = (X[te] @ w for w in fit(X[~te], y[~te], plate[~te]))
        res = [auc_pairs(y[te], s) for s in (zscore(a) + zscore(b), a, b)]
        wins += [r[0] for r in res]
        pairs += res[0][1]
        per_plate[str(k)] = round(float(res[0][0] / res[0][1]), 3)
    if pairs == 0:
        raise SystemExit("Outcome is constant within every plate: the gene effect "
                         "cannot be separated from the plate effect.")
    return wins / pairs, per_plate


def load(path):
    d = pd.read_csv(path)
    X = d[[c for c in d.columns if c.startswith("gene_")]]
    X = X.fillna(X.median()).to_numpy(float)
    plate = d["sample_id"].astype(str).str.split("-").str[0].to_numpy()
    return X, d["outcome"].to_numpy(int), plate


def main():
    X, y, plate = load(sys.argv[1])
    if len(np.unique(plate)) < 2:
        raise SystemExit("Need at least two plates for leave-one-plate-out.")
    aucs, per_plate = evaluate(X, y, plate)
    print("ensemble / ridge / top-k:", aucs.round(3), per_plate)
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": float(aucs[0])}, f)


if __name__ == "__main__":
    main()
