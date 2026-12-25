"""Estimate how well gene expression predicts `outcome` in new patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Method
- Samples from the same patient are correlated, so every split is made by
  patient_id (StratifiedGroupKFold). A random sample-level split would let the
  model recognise patients it has already seen and inflates AUC (about 0.85 here).
- Model: standardise the 2000 log2 gene columns, then L2 logistic regression
  (C fixed at 0.1 before looking at results). No gene selection is done.
- AUC estimate: pooled out-of-fold AUC, averaged over 5 repeated grouped CV splits.
- Diagnostics printed to stdout only: patient-level label-permutation p-value
  and a patient-level bootstrap 95% CI. Only {"auc": ...} is written to OUTPUT.json.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

N_REPEATS = 5
N_SPLITS = 5
N_PERMUTATIONS = 50
N_BOOTSTRAP = 500
C_REG = 0.1
SEED = 0


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=C_REG, max_iter=5000))


def grouped_oof_auc(X, y, groups, n_repeats, seed=SEED):
    """Mean over repeats of pooled out-of-fold AUC with patient-grouped folds."""
    aucs = []
    for r in range(n_repeats):
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed + r)
        oof = np.zeros(len(y))
        for tr, te in cv.split(X, y, groups):
            model = make_model().fit(X[tr], y[tr])
            oof[te] = model.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs))


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    if "patient_id" in df.columns:
        groups = df["patient_id"].astype(str).values
    else:
        groups = df["sample_id"].astype(str).values
    X = df[gene_cols].to_numpy(dtype=float)
    y = df["outcome"].astype(int).to_numpy()

    if len(np.unique(y)) < 2:
        raise ValueError("outcome has only one class; AUC is undefined")

    # Main estimate
    auc = grouped_oof_auc(X, y, groups, N_REPEATS)
    print(f"samples={len(y)} patients={len(np.unique(groups))} genes={len(gene_cols)}")
    print(f"patient-grouped CV AUC (mean of {N_REPEATS} repeats): {auc:.3f}")

    # Diagnostic: how much a leaky sample-level split would inflate the result
    leaky = []
    for r in range(3):
        cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED + r)
        oof = np.zeros(len(y))
        for tr, te in cv.split(X, y):
            oof[te] = make_model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        leaky.append(roc_auc_score(y, oof))
    print(f"diagnostic, NOT valid (sample-level split) AUC: {np.mean(leaky):.3f}")

    # Permutation null: shuffle outcome across patients (keeps each patient's label whole)
    rng = np.random.default_rng(SEED)
    pat_ids, first_idx = np.unique(groups, return_index=True)
    pat_label = y[first_idx]
    inv = np.searchsorted(pat_ids, groups)
    null = []
    for _ in range(N_PERMUTATIONS):
        perm_label = rng.permutation(pat_label)[inv]
        null.append(grouped_oof_auc(X, perm_label, groups, 1, seed=SEED))
    null = np.array(null)
    p_value = (1 + np.sum(null >= auc)) / (1 + len(null))
    print(f"permutation null AUC: mean {null.mean():.3f}, 95th pct {np.percentile(null, 95):.3f}; "
          f"p={p_value:.3f} ({N_PERMUTATIONS} perms)")

    # Patient-level bootstrap CI on the observed AUC (resample patients, not samples)
    # Uses one out-of-fold prediction per sample from the main CV, resampled by patient.
    oof_pred = np.zeros(len(y))
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    for tr, te in cv.split(X, y, groups):
        oof_pred[te] = make_model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    boot = []
    for _ in range(N_BOOTSTRAP):
        pick = rng.integers(0, len(pat_ids), len(pat_ids))
        idx = np.concatenate([np.where(inv == k)[0] for k in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        boot.append(roc_auc_score(y[idx], oof_pred[idx]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"single-split bootstrap 95% CI (patients resampled): [{lo:.3f}, {hi:.3f}]")

    with open(out_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
