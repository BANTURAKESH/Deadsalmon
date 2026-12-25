"""Estimate how well gene expression predicts `outcome` in new patients.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

The input has one row per sample with columns sample_id, patient_id, outcome
and gene_* expression columns. Several samples can belong to the same patient
and share an outcome, so every cross-validation split keeps each patient's
samples together. Otherwise the model would be tested on people it has already
seen, and the AUC would be too optimistic.

The model is standardized L2 logistic regression on all genes. Its out-of-fold
AUC is averaged over repeated patient-grouped 5-fold CV. The file also reports
the AUC from label-shuffled runs, as a chance reference.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_SPLITS = 5
N_REPEATS = 10
N_PERMUTATIONS = 5
C = 0.01  # strong L2 penalty: 2000 genes, roughly 90 patients


def load(path):
    df = pd.read_csv(path)
    genes = [c for c in df.columns if c.startswith("gene_")]
    if not genes:
        raise ValueError("no gene_* columns found")
    X = df[genes].to_numpy(dtype=float)
    if np.isnan(X).any():
        # Fill missing expression with each gene's column median.
        col_med = np.nanmedian(X, axis=0)
        idx = np.where(np.isnan(X))
        X[idx] = col_med[idx[1]]
    y = df["outcome"].astype(int).to_numpy()
    groups = df["patient_id"].astype(str).to_numpy()
    return X, y, groups


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def grouped_cv_auc(X, y, groups, seed, label_seed=None):
    """Pooled out-of-fold AUC for one repeat of patient-grouped CV."""
    if label_seed is not None:
        y = np.random.RandomState(label_seed).permutation(y)
    n_pos_patients = len(np.unique(groups[y == 1]))
    n_neg_patients = len(np.unique(groups[y == 0]))
    n_splits = min(N_SPLITS, n_pos_patients, n_neg_patients)
    if n_splits < 2:
        raise ValueError("need at least 2 patients per outcome class")
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for tr, te in skf.split(X, y, groups):
        model = make_model()
        model.fit(X[tr], y[tr])
        oof[te] = model.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, oof)


def main(inp, out):
    warnings.filterwarnings("ignore")
    X, y, groups = load(inp)

    aucs = [grouped_cv_auc(X, y, groups, seed=r) for r in range(N_REPEATS)]
    # Chance reference: same CV with shuffled labels.
    null = [grouped_cv_auc(X, y, groups, seed=r, label_seed=1000 + r)
            for r in range(N_PERMUTATIONS)]

    auc = float(np.mean(aucs))
    with open(out, "w") as f:
        json.dump({"auc": auc}, f)

    # Diagnostics go to stdout only; OUTPUT.json holds just the AUC.
    print(f"samples={len(y)} patients={len(np.unique(groups))}")
    print(f"grouped-CV AUC mean={auc:.4f} sd_across_repeats={np.std(aucs):.4f}")
    print(f"shuffled-label AUC mean={np.mean(null):.4f} (chance reference)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
