"""Predict progression (outcome) from gene expression.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Design choices (fixed before looking at results, not tuned on the outcome):
- Each patient contributes several samples with the same outcome, so folds are
  grouped by patient_id (StratifiedGroupKFold). Sample-level CV would let the
  model recognise patients it was trained on and inflate the AUC.
- One pre-specified model: standardise genes, then L2 logistic regression on
  all genes (C=0.1). No feature selection or model search on the outcome.
- AUC = pooled out-of-fold AUC, averaged over 10 different fold splits.
- A label-permutation test (outcome shuffled across patients) gives a null
  reference; it is printed to stdout, not written to the JSON.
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

warnings.filterwarnings("ignore")

N_SPLITS = 5
N_REPEATS = 10
N_PERMUTATIONS = 100
C_REG = 0.1
SEED = 0


def make_model():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=C_REG, max_iter=5000))


def grouped_cv_auc(X, y, groups, n_repeats, seed=SEED):
    """Mean over repeats of the pooled out-of-fold AUC."""
    n_splits = min(N_SPLITS, len(np.unique(groups)))
    aucs = []
    for r in range(n_repeats):
        skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                   random_state=seed + r)
        oof = np.zeros(len(y))
        for tr, te in skf.split(X, y, groups):
            model = make_model()
            model.fit(X[tr], y[tr])
            oof[te] = model.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs))


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    if not gene_cols:
        raise SystemExit("no gene_ columns found")
    if "patient_id" in df.columns:
        groups = df["patient_id"].astype(str).values
    else:
        # Without patient ids we cannot group; fall back to one group per row.
        print("WARNING: no patient_id column; using sample-level folds")
        groups = np.arange(len(df)).astype(str)
    X = df[gene_cols].astype(float).values
    y = df["outcome"].astype(int).values

    auc = grouped_cv_auc(X, y, groups, N_REPEATS)
    print("Grouped CV AUC (mean over %d repeats): %.3f" % (N_REPEATS, auc))

    # Permutation null: shuffle outcome across patients (whole patient moves).
    rng = np.random.default_rng(SEED)
    pat_ids, first_idx = np.unique(groups, return_index=True)
    pat_y = y[first_idx]
    row_pos = {p: i for i, p in enumerate(pat_ids)}
    row_pat = np.array([row_pos[g] for g in groups])
    null = []
    for _ in range(N_PERMUTATIONS):
        yp = rng.permutation(pat_y)[row_pat]
        null.append(grouped_cv_auc(X, yp, groups, n_repeats=1,
                                   seed=int(rng.integers(1 << 30))))
    null = np.array(null)
    p_val = (1 + np.sum(null >= auc)) / (1 + len(null))
    print("Permutation null: mean %.3f, 95th pct %.3f; p = %.3f"
          % (null.mean(), np.percentile(null, 95), p_val))

    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
