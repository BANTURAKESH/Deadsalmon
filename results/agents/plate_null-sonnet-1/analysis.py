"""Predict progression from gene expression without crediting assay-plate effects.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Plate (the part of sample_id before '-') can be associated with outcome, and shifts
expression. Therefore:
  * plate offsets are estimated on training data only, as the midpoint of the two
    class means on each plate, so they do not absorb the outcome difference;
  * each plate is held out in turn, and AUC counts only (progressor, non-progressor)
    pairs from the same plate, so knowing the plate cannot help.
An estimate below 0.5 is reported as 0.5 (no predictive ability).
The model is fixed in advance (no tuning on the evaluation data): the average of
ridge logistic regressions on the top 20, top 100 and all genes, with gene selection
repeated inside every training fold.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

GENE_COUNTS = (20, 100, None)  # None = all genes
C = 0.01
N_PERMUTATIONS = 200
PERMUTATION_SECONDS = 25


def plate_offsets_removed(X, y, plate):
    """Subtract each plate's class-balanced midpoint. Drops single-class plates."""
    out, keep = X.copy(), np.zeros(len(y), bool)
    for p in np.unique(plate):
        m = plate == p
        if len(np.unique(y[m])) == 2:
            out[m] -= (X[m & (y == 0)].mean(0) + X[m & (y == 1)].mean(0)) / 2
            keep |= m
    return out[keep], y[keep]


def fit_predict(X_train, y_train, X_test):
    mu, sd = X_train.mean(0), X_train.std(0)
    sd[sd == 0] = 1
    A, B = (X_train - mu) / sd, (X_test - mu) / sd
    diff = A[y_train == 1].mean(0) - A[y_train == 0].mean(0)
    within = np.sqrt((A[y_train == 1].var(0) + A[y_train == 0].var(0)) / 2) + 1e-8
    order = np.argsort(-np.abs(diff / within))
    score = np.zeros(len(B))
    for k in GENE_COUNTS:
        genes = order[:k]
        model = LogisticRegression(C=C, max_iter=2000).fit(A[:, genes], y_train)
        score += model.predict_proba(B[:, genes])[:, 1]
    return score / len(GENE_COUNTS)


def evaluate(X, y, plate):
    """Return the within-plate AUC, or None if no fold can be evaluated."""
    plates = np.unique(plate)
    total = pairs = 0.0
    if len(plates) > 1:
        for p in plates:
            test = plate == p
            n1 = y[test].sum()
            n_pairs = n1 * (test.sum() - n1)
            if n_pairs == 0:
                continue
            A, b = plate_offsets_removed(X[~test], y[~test], plate[~test])
            if len(b) == 0:
                continue
            total += n_pairs * roc_auc_score(y[test], fit_predict(A, b, X[test]))
            pairs += n_pairs
    else:  # a single plate: ordinary repeated stratified cross-validation
        k = min(5, np.bincount(y, minlength=2).min())
        if k < 2:
            return None
        for seed in range(3):
            score = np.zeros(len(y))
            for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(X, y):
                score[te] = fit_predict(X[tr], y[tr], X[te])
            total += roc_auc_score(y, score)
            pairs += 1
    return total / pairs if pairs else None


def permutation_p(X, y, plate, observed):
    """Shuffle outcomes within plate, keeping the plate/outcome association."""
    import time
    rng, start, null = np.random.default_rng(0), time.time(), []
    while len(null) < N_PERMUTATIONS and time.time() - start < PERMUTATION_SECONDS:
        yp = y.copy()
        for p in np.unique(plate):
            idx = np.flatnonzero(plate == p)
            yp[idx] = rng.permutation(y[idx])
        a = evaluate(X, yp, plate)
        if a is not None:
            null.append(a)
    p_value = (1 + sum(a >= observed for a in null)) / (1 + len(null))
    return p_value, len(null)


def main(input_path, output_path):
    warnings.filterwarnings("ignore")
    df = pd.read_csv(input_path)
    genes = [c for c in df.columns if c.startswith("gene_")]
    X = df[genes].to_numpy(float)
    X = np.where(np.isnan(X), np.nan_to_num(np.nanmedian(X, axis=0)), X)
    y = df["outcome"].to_numpy(int)
    ids = df["sample_id"].astype(str)
    if ids.str.contains("-").all():
        plate = ids.str.rsplit("-", n=1).str[0].to_numpy()
    else:
        plate = np.zeros(len(df), int).astype(str)

    print(pd.crosstab(plate, y, rownames=["plate"], colnames=["outcome"]))
    auc = evaluate(X, y, plate)
    if auc is None:
        print("Outcome cannot be separated from plate (or too few cases); reporting 0.5.")
        auc = 0.5
    else:
        p_value, n = permutation_p(X, y, plate, auc)
        print(f"Within-plate AUC {auc:.3f}; permutation p = {p_value:.4f} ({n} shuffles)")
        if auc < 0.5:
            print("Below chance: no evidence of signal; reporting 0.5 for new patients.")
            auc = 0.5

    with open(output_path, "w") as f:
        json.dump({"auc": round(float(auc), 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
