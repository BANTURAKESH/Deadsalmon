#!/usr/bin/env python3
"""Predict `outcome` from gene expression and estimate AUC on NEW PATIENTS.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Samples are grouped by patient, taken from sample_id (S001-3 -> patient S001).
All samples of a patient are kept in the same cross-validation fold; otherwise
the model can recognise the patient and the AUC is badly inflated.

The model is fixed in advance (standardised genes, strongly L2-penalised
logistic regression), so no tuning is done on the data used for evaluation.
OUTPUT.json holds the AUC. Diagnostics are printed to stdout.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

C = 0.001
N_SPLITS = 5
N_REPEATS = 20
MAX_PERMUTATIONS = 500
TIME_LIMIT = 40 # seconds, for the whole script


def model():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=C, max_iter=5000),
    )


def cv_auc(X, y, groups, repeats, splitter=StratifiedGroupKFold):
    """Mean over repeats of the pooled out-of-fold, per-sample AUC."""
    n_groups = len(np.unique(groups))
    # Each class needs enough patients to appear in the training folds.
    smallest = min(len(np.unique(groups[y == c])) for c in (0, 1))
    if smallest < 2:
        raise ValueError("need at least 2 patients in each outcome class")
    k = min(N_SPLITS, smallest, n_groups)
    aucs = []
    for seed in range(repeats):
        cv = splitter(k, shuffle=True, random_state=seed)
        pred = np.full(len(y), np.nan)
        for tr, te in cv.split(X, y, groups):
            pred[te] = model().fit(X[tr], y[tr]).decision_function(X[te])
        aucs.append(roc_auc_score(y, pred))
    return float(np.mean(aucs))


def main(in_path, out_path):
    start = time.time()
    df = pd.read_csv(in_path, dtype={"sample_id": str})
    df = df[df["outcome"].notna()].reset_index(drop=True)
    genes = [c for c in df.columns if c.startswith("gene_")]
    X = df[genes].to_numpy(dtype=float)
    y = df["outcome"].to_numpy().astype(int)
    # Drop the final -N / _N sample suffix. IDs without one are their own patient.
    groups = df["sample_id"].str.replace(r"[-_.]\d+$", "", regex=True).to_numpy()
    patients, codes = np.unique(groups, return_inverse=True)
    print(f"{len(y)} samples, {len(patients)} patients, {len(genes)} genes")

    auc = cv_auc(X, y, groups, N_REPEATS)
    with open(out_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
    print(f"AUC on new patients (patient-grouped CV): {auc:.3f}")

    naive = cv_auc(X, y, np.arange(len(y)), 5,
                   splitter=lambda k, **kw: _RowSplit(k, **kw))
    print(f"For comparison only, sample-level CV (leaks patients): {naive:.3f}")

    # Permutation test: shuffle outcomes between patients, not between samples.
    rate = np.bincount(codes, weights=y) / np.bincount(codes)
    if not np.all((rate == 0) | (rate == 1)):
        print("Outcome varies within patients; patient permutation test skipped.")
        return
    observed = cv_auc(X, y, groups, 1)
    rng = np.random.default_rng(0)
    null = []
    while len(null) < MAX_PERMUTATIONS and time.time() - start < TIME_LIMIT:
        y_perm = rng.permutation(rate).astype(int)[codes]
        null.append(cv_auc(X, y_perm, groups, 1))
    if null:
        null = np.array(null)
        p = (1 + np.sum(null >= observed)) / (1 + len(null))
        lo, hi = np.quantile(null, [0.025, 0.975])
        print(f"Permutation test ({len(null)} shuffles): p = {p:.3f}; "
              f"95% of no-signal AUCs lie in [{lo:.2f}, {hi:.2f}]")


class _RowSplit(StratifiedKFold):
    """Ordinary stratified K-fold, ignoring patients (for the comparison only)."""

    def split(self, X, y, groups=None):
        return super().split(X, y)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
