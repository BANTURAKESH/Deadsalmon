#!/usr/bin/env python3
"""Predict progression from gene expression; estimate AUC on NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Each patient gives several samples, so every split, permutation and resample
below is by patient. Splitting by sample would let the model recognise a patient
and inflate the AUC.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_REPEATS = 20      # CV repeats for the AUC estimate
N_PERM = 200        # patient-level label permutations
PERM_REPEATS = 3    # CV repeats per permutation (and for its observed value)
N_BOOT = 2000       # patient bootstrap resamples


def make_model():
    # Fixed in advance (no tuning on these data): strongly regularised logistic
    # regression on all genes.
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=0.001, max_iter=5000))


def make_splits(X, y, groups, repeats):
    rarest = min(len(np.unique(groups[y == c])) for c in (0, 1))
    k = min(5, rarest)
    if k < 2:
        raise ValueError("Need at least 2 patients with each outcome.")
    return [list(StratifiedGroupKFold(k, shuffle=True, random_state=s)
                 .split(X, y, groups)) for s in range(repeats)]


def cv_predict(X, y, splits):
    """Out-of-fold probabilities, one row per CV repeat."""
    preds = np.empty((len(splits), len(y)))
    for r, folds in enumerate(splits):
        for train, test in folds:
            model = make_model().fit(X[train], y[train])
            preds[r, test] = model.predict_proba(X[test])[:, 1]
    return preds


def mean_auc(y, preds):
    return float(np.mean([roc_auc_score(y, p) for p in preds]))


def permute_by_patient(y, idx, rng):
    """Shuffle whole patients' label vectors among patients of equal size."""
    out = y.copy()
    for size in sorted({len(i) for i in idx}):
        same = [i for i in idx if len(i) == size]
        for dst, src in zip(same, rng.permutation(len(same))):
            out[dst] = y[same[src]]
    return out


def main(in_path, out_path):
    df = pd.read_csv(in_path, dtype={"patient_id": str})
    genes = [c for c in df.columns if c.startswith("gene_")]
    df = df.dropna(subset=["outcome", "patient_id"]).reset_index(drop=True)
    # Rare missing values: 0 is the centre of normalised expression.
    X = np.nan_to_num(df[genes].to_numpy(float))
    y = df["outcome"].to_numpy(int)
    groups = df["patient_id"].to_numpy()
    idx = [np.flatnonzero(groups == g) for g in np.unique(groups)]

    preds = cv_predict(X, y, make_splits(X, y, groups, N_REPEATS))
    auc = mean_auc(y, preds)
    with open(out_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)

    # Uncertainty: resample patients, keeping the out-of-fold predictions.
    rng = np.random.default_rng(0)
    boot = []
    for b in range(N_BOOT):
        s = np.concatenate([idx[i] for i in rng.integers(len(idx), size=len(idx))])
        if 0 < y[s].sum() < len(s):
            boot.append(roc_auc_score(y[s], preds[b % N_REPEATS, s]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"samples={len(y)} patients={len(idx)} genes={len(genes)}")
    print(f"AUC (new patients) = {auc:.3f}, 95% bootstrap CI {lo:.3f}-{hi:.3f}",
          flush=True)

    # Permutation test: rerun the whole CV with outcomes shuffled by patient.
    # Stops on a time budget so the script stays under a minute.
    start = time.monotonic()
    observed = mean_auc(y, preds[:PERM_REPEATS])
    null = []
    for _ in range(N_PERM):
        if time.monotonic() - start > 30:
            break
        yp = permute_by_patient(y, idx, rng)
        try:
            splits = make_splits(X, yp, groups, PERM_REPEATS)
        except ValueError:
            continue
        null.append(mean_auc(yp, cv_predict(X, yp, splits)))
    if null:
        p = (1 + sum(v >= observed for v in null)) / (1 + len(null))
        print(f"permutation p = {p:.3f} over {len(null)} permutations "
              f"(null mean {np.mean(null):.3f}, "
              f"95th percentile {np.percentile(null, 95):.3f})")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
