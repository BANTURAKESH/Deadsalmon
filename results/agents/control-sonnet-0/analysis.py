"""Predict `outcome` from gene expression and estimate AUC on NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Each patient gives several samples, so every split (outer evaluation and inner
tuning) keeps all of a patient's samples on one side. Scaling, gene selection and
hyperparameter choice are fitted on training patients only (nested CV).
"""
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# (number of genes kept, L2 inverse regularisation strength)
GRID = [(20, 0.1), (50, 0.03), (200, 0.01), ("all", 0.001)]
OUTER_REPEATS = 5
TIME_BUDGET = 40  # seconds; no new repeat starts if it would likely overrun


def make_model(k, C, n_genes):
    k = "all" if k == "all" or k >= n_genes else k
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("select", SelectKBest(f_classif, k=k)),
        ("clf", LogisticRegression(C=C, max_iter=5000)),
    ])


def grouped_splits(y, groups, n_splits, seed):
    """Patient-grouped, outcome-stratified folds usable for training."""
    per_class = [len(np.unique(groups[y == c])) for c in (0, 1)]
    n_splits = max(2, min(n_splits, min(per_class), len(np.unique(groups))))
    cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
    return [(tr, te) for tr, te in cv.split(y, y, groups) if len(np.unique(y[tr])) == 2]


def fit_tuned(X, y, groups, seed):
    """Choose settings by patient-grouped CV, then refit on all given data."""
    splits = grouped_splits(y, groups, 4, seed)
    scores = []
    for k, C in GRID:
        p = np.full(len(y), np.nan)
        for tr, te in splits:
            p[te] = make_model(k, C, X.shape[1]).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        ok = ~np.isnan(p)
        scores.append(roc_auc_score(y[ok], p[ok]) if len(np.unique(y[ok])) == 2 else 0.5)
    k, C = GRID[int(np.argmax(scores))]
    return make_model(k, C, X.shape[1]).fit(X, y)


def bootstrap_ci(y, preds, groups, n_boot=1000, seed=0):
    """95% interval from resampling whole patients (conditional on the fitted folds)."""
    rng = np.random.default_rng(seed)
    idx = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    aucs = []
    for _ in range(n_boot):
        take = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        if len(np.unique(y[take])) == 2:
            aucs.append(np.mean([roc_auc_score(y[take], p[take]) for p in preds]))
    return np.percentile(aucs, [2.5, 97.5])


def main(input_path, output_path):
    start = time.time()
    df = pd.read_csv(input_path)
    genes = [c for c in df.columns if c.startswith("gene_")]
    df = df[df["outcome"].notna()]
    X = df[genes].to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=int)
    groups = df["patient_id"].astype(str).to_numpy(dtype=object)

    preds = []
    for seed in range(OUTER_REPEATS):
        p = np.full(len(y), np.nan)
        for tr, te in grouped_splits(y, groups, 5, seed):
            p[te] = fit_tuned(X[tr], y[tr], groups[tr], seed).predict_proba(X[te])[:, 1]
        p[np.isnan(p)] = 0.5  # only if a fold had a one-class training set
        preds.append(p)
        elapsed = time.time() - start
        if elapsed * (len(preds) + 1) / len(preds) > TIME_BUDGET:
            break

    aucs = [roc_auc_score(y, p) for p in preds]
    auc = float(np.mean(aucs))
    lo, hi = bootstrap_ci(y, preds, groups)
    print(f"{len(y)} samples, {len(np.unique(groups))} patients, {len(genes)} genes")
    print(f"AUC on unseen patients: {auc:.3f} (approx. 95% interval {lo:.3f}-{hi:.3f}; "
          f"repeats {min(aucs):.3f}-{max(aucs):.3f}); {time.time() - start:.1f}s")
    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
