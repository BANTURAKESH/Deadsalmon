"""Predict `outcome` from gene expression, free of assay-plate confounding.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Outcome rates can differ between plates, and plates shift expression, so a pooled
cross-validated AUC rewards recognising the plate. Here:
  * genes and outcome are centred per plate using TRAINING patients only, so the
    model can only learn within-plate differences;
  * gene selection, scaling and fitting all happen inside each training fold;
  * AUC counts only progressor/non-progressor pairs from the same plate and the
    same held-out fold, averaged over repeated stratified cross-validation.
The classifier is a fixed (untuned) average of ridge on all genes and a
correlation-weighted score on the 20 strongest genes.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

N_FOLDS, N_REPEATS, TOP_K, SEED = 5, 20, 20, 0


def load(path):
    df = pd.read_csv(path)
    df = df[df["outcome"].notna()]
    X = df[[c for c in df.columns if c.startswith("gene_")]].to_numpy(float)
    y = df["outcome"].to_numpy(int)
    plate = pd.factorize(df["sample_id"].astype(str).str.rsplit("-", n=1).str[0])[0]
    return X, y, plate


def fit_score(Xtr, ytr, ptr, Xte):
    """Fit on the training fold, return scores for the test patients.

    Scores are comparable within a plate only (plate offsets are not modelled).
    """
    med = np.nan_to_num(np.nanmedian(Xtr, axis=0))
    Xtr = np.where(np.isnan(Xtr), med, Xtr)
    Xte = np.where(np.isnan(Xte), med, Xte)
    Xc, yc = Xtr.copy(), ytr.astype(float)
    for k in np.unique(ptr):
        m = ptr == k
        Xc[m] -= Xc[m].mean(0)
        yc[m] -= yc[m].mean()
    sd = Xc.std(0)
    sd[sd == 0] = np.inf
    Xc = Xc / sd
    Xt = (Xte - Xtr.mean(0)) / sd
    r = Xc.T @ yc
    K = Xc @ Xc.T
    w_ridge = Xc.T @ np.linalg.solve(K + np.trace(K) / len(K) * np.eye(len(K)), yc)
    w_top = np.zeros_like(r)
    top = np.argsort(-np.abs(r))[:TOP_K]
    w_top[top] = r[top]
    score = np.zeros(len(Xt))
    for w in (w_ridge, w_top):
        score += Xt @ w / ((Xc @ w).std() + 1e-12)
    return score


def folds(y, plate, rng):
    """Random folds balanced on plate x outcome."""
    f, start = np.empty(len(y), int), 0
    for k in np.unique(plate):
        for c in (0, 1):
            idx = rng.permutation(np.flatnonzero((plate == k) & (y == c)))
            f[idx] = (start + np.arange(len(idx))) % N_FOLDS
            start += len(idx) if c else 0
    return f


def cv_auc(X, y, plate, n_repeats=N_REPEATS, seed=SEED):
    rng = np.random.default_rng(seed)
    wins = pairs = 0.0
    for _ in range(n_repeats):
        f = folds(y, plate, rng)
        for i in range(N_FOLDS):
            te = np.flatnonzero(f == i)
            tr = f != i
            if len(te) == 0 or len(np.unique(y[tr])) < 2:
                continue
            s = fit_score(X[tr], y[tr], plate[tr], X[te])
            for k in np.unique(plate[te]):
                m = plate[te] == k
                yy = y[te][m]
                n1, n0 = (yy == 1).sum(), (yy == 0).sum()
                if n1 and n0:
                    wins += rankdata(s[m])[yy == 1].sum() - n1 * (n1 + 1) / 2
                    pairs += n1 * n0
    if pairs == 0:
        raise SystemExit("AUC not estimable: no plate contains both outcomes, "
                         "so outcome and plate cannot be separated.")
    return wins / pairs


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    auc = cv_auc(*load(sys.argv[1]))
    with open(sys.argv[2], "w") as fh:
        json.dump({"auc": round(float(auc), 4)}, fh)
    print(f"within-plate cross-validated AUC: {auc:.3f}")
