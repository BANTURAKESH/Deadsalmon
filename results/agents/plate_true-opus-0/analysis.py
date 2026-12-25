"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC of a gene-expression classifier on new patients, free of plate
(batch) confounding:
 * Repeated 10-fold CV, stratified by plate x outcome.
 * All gene selection, scaling, plate adjustment and weighting use training folds only.
   Genes are tested with gene ~ plate + outcome, so plate differences earn no weight.
 * Classifier: diagonal LDA on genes with BH FDR < 0.10 (at least the top 10 genes).
 * AUC counts only progressor/non-progressor pairs from the same plate and test fold,
   so recognising the plate cannot raise the score.
No setting is tuned on the data.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

FOLDS, REPEATS, FDR, MIN_GENES, SEED = 10, 20, 0.10, 10, 0


def load(path):
    d = pd.read_csv(path)
    y = d["outcome"].to_numpy(int)
    plate = pd.factorize(d["sample_id"].astype(str).str.split("-").str[0], sort=True)[0]
    X = d[[c for c in d.columns if c.startswith("gene_")]].to_numpy(float)
    return X, y, plate


def fit(X, y, plate):
    """Linear weights from the within-plate outcome effect of each gene."""
    med = np.nan_to_num(np.nanmedian(X, axis=0))
    X = np.where(np.isnan(X), med, X)
    R, r = X.copy(), y.astype(float)
    for p in np.unique(plate):
        m = plate == p
        R[m] -= R[m].mean(0)
        r[m] -= r[m].mean()
    df = len(y) - len(np.unique(plate)) - 1
    srr = r @ r
    w = np.zeros(X.shape[1])
    if srr < 1e-9 or df < 1:  # outcome fully determined by plate
        return w, med
    beta = r @ R / srr
    var = np.maximum(((R - np.outer(r, beta)) ** 2).sum(0) / df, 1e-12)
    pval = 2 * stats.t.sf(np.abs(beta) / np.sqrt(var / srr), df)
    keep = stats.false_discovery_control(pval) < FDR
    keep[np.argsort(pval)[:MIN_GENES]] = True
    w[keep] = beta[keep] / var[keep]
    return w, med


def make_folds(y, plate, rng):
    """Deal samples to folds in turn within each plate x outcome group."""
    f = np.empty(len(y), int)
    for p in np.unique(plate):
        start = rng.integers(FOLDS)
        for c in (0, 1):  # same start, so test folds tend to hold both classes
            i = rng.permutation(np.flatnonzero((plate == p) & (y == c)))
            f[i] = (start + np.arange(len(i))) % FOLDS
    return f


def cv_auc(X, y, plate, repeats=REPEATS, seed=SEED):
    rng = np.random.default_rng(seed)
    wins = pairs = 0.0
    for _ in range(repeats):
        f = make_folds(y, plate, rng)
        for k in range(FOLDS):
            te = f == k
            if not te.any():
                continue
            w, med = fit(X[~te], y[~te], plate[~te])
            s = np.where(np.isnan(X[te]), med, X[te]) @ w
            yt, pt = y[te], plate[te]
            for p in np.unique(pt):
                a, b = s[(pt == p) & (yt == 1)], s[(pt == p) & (yt == 0)]
                diff = a[:, None] - b[None]
                wins += (diff > 0).sum() + 0.5 * (diff == 0).sum()
                pairs += diff.size
    return float(wins / pairs) if pairs else 0.5


if __name__ == "__main__":
    auc = cv_auc(*load(sys.argv[1]))
    with open(sys.argv[2], "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)
