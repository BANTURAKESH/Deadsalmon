"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Cross-validated AUC for predicting `outcome` from gene expression, free of assay-plate
effects. Plate (the prefix of sample_id) can be associated with both expression and
outcome, so an ordinary CV AUC partly measures plate recognition. Here:
  * gene and outcome plate means are estimated on training samples only and removed
    (equivalent to fitting plate as a covariate);
  * all imputation, scaling and gene selection happens inside training folds;
  * AUC compares only progressor / non-progressor pairs from the SAME plate.
The model is fixed in advance: the average of a ridge on all genes and a ridge on the 20
most associated genes. No model is chosen by its CV score.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold

N_FOLDS, N_REPEATS, TOP_K = 5, 10, 20


def load(path):
    d = pd.read_csv(path)
    d = d[d["outcome"].notna()].reset_index(drop=True)
    X = d.filter(regex=r"^gene_").apply(pd.to_numeric, errors="coerce").to_numpy(float)
    y = d["outcome"].to_numpy(int)
    plate = d["sample_id"].astype(str).str.split("-").str[0].to_numpy(str)
    return X, y, plate


def plate_center(A, plate, ref):
    """Subtract plate means computed on `ref` rows (overall ref mean if plate unseen)."""
    out = np.empty_like(A)
    for q in np.unique(plate):
        r = ref & (plate == q)
        out[plate == q] = A[plate == q] - A[r if r.any() else ref].mean(0)
    return out


def ridge_scores(Ztr, ytr, Zte):
    """Kernel ridge with penalty equal to the mean kernel diagonal."""
    K = Ztr @ Ztr.T
    a = np.linalg.solve(K + np.trace(K) / len(K) * np.eye(len(K)), ytr)
    w = Ztr.T @ a
    return Zte @ w / ((Ztr @ w).std() + 1e-12)


def fit_predict(X, y, plate, tr):
    """Fit on rows `tr`, return scores for the remaining rows."""
    if np.isnan(X).any():
        X = np.where(np.isnan(X), np.nan_to_num(np.nanmedian(X[tr], axis=0)), X)
    Z = plate_center(X, plate, tr)
    r = plate_center(y.astype(float), plate, tr)[tr]
    sd = Z[tr].std(0)
    Z = Z / np.where(sd > 1e-9, sd, np.inf)
    top = np.argsort(-np.abs(Z[tr].T @ r))[:TOP_K]
    return ridge_scores(Z[tr], r, Z[~tr]) + ridge_scores(Z[tr][:, top], r, Z[~tr][:, top])


def within_plate_auc(y, s, plate):
    """Fraction of same-plate (progressor, non-progressor) pairs ranked correctly."""
    wins = pairs = 0.0
    for q in np.unique(plate):
        m = plate == q
        n1 = int((y[m] == 1).sum())
        n0 = int((y[m] == 0).sum())
        if n1 and n0:
            wins += rankdata(s[m])[y[m] == 1].sum() - n1 * (n1 + 1) / 2
            pairs += n1 * n0
    return wins / pairs if pairs else float("nan")


def cv_auc(X, y, plate, repeats=N_REPEATS, seed=0):
    strata = pd.factorize(pd.Series(plate) + "|" + pd.Series(y).astype(str))[0]
    if np.bincount(strata).min() < N_FOLDS:
        strata = y
    aucs = []
    for k in range(repeats):
        s = np.zeros(len(y))
        folds = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed + k)
        for tr_i, te_i in folds.split(X, strata):
            tr = np.zeros(len(y), bool)
            tr[tr_i] = True
            s[~tr] = fit_predict(X, y, plate, tr)
        aucs.append(within_plate_auc(y, s, plate))
    return float(np.mean(aucs))


def main():
    X, y, plate = load(sys.argv[1])
    auc = cv_auc(X, y, plate)
    if not np.isfinite(auc):
        sys.exit("No plate contains both outcomes: plate and outcome cannot be separated.")
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main()
