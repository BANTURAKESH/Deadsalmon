"""Estimate how well gene expression predicts progression (outcome).

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Method
- Samples from the same patient are kept together: all folds are split by
  patient_id, so no patient appears in both training and test data. Outcome
  is constant within a patient, so the effective sample size is the number
  of patients, not rows.
- Model: standardised genes -> L2 logistic regression (C=0.01). Standardisation
  is fitted inside each training fold.
- Estimate: mean out-of-fold ROC AUC over repeated patient-grouped,
  outcome-stratified 5-fold CV (several random repeats).
- A label-permutation null (outcome shuffled across patients) is also computed
  and printed as a sanity check; it should sit near 0.5.
- Output: {"auc": <mean out-of-fold AUC>} written to OUTPUT.json.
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

C_REG = 0.01
N_REPEATS = 10
N_SPLITS = 5


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=C_REG, max_iter=2000))


def grouped_oof_auc(X, y, groups, seed):
    """Pooled out-of-fold AUC for one repeat of patient-grouped CV."""
    oof = np.zeros(len(y))
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    for tr, te in cv.split(X, y, groups):
        model = make_model()
        model.fit(X[tr], y[tr])
        oof[te] = model.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, oof)


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    genes = [c for c in df.columns if c.startswith("gene_")]
    X = df[genes].to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=int)
    groups = df["patient_id"].to_numpy()

    # Number of folds cannot exceed the number of patients in either class.
    pat = pd.Series(y).groupby(groups).first()
    n_per_class = int(pat.value_counts().min())
    global N_SPLITS
    N_SPLITS = max(2, min(N_SPLITS, n_per_class))

    aucs = [grouped_oof_auc(X, y, groups, seed) for seed in range(N_REPEATS)]
    auc = float(np.mean(aucs))

    # Permutation null: shuffle outcome across patients (keeps patient structure).
    rng = np.random.RandomState(0)
    null = []
    for seed in range(3):
        perm = dict(zip(pat.index, rng.permutation(pat.values)))
        y_perm = np.array([perm[p] for p in groups])
        null.append(grouped_oof_auc(X, y_perm, groups, seed))

    print(f"patients={len(pat)} samples={len(df)} genes={len(genes)} folds={N_SPLITS}")
    print(f"grouped-CV AUC (mean of {N_REPEATS} repeats) = {auc:.3f} "
          f"(sd {np.std(aucs):.3f})")
    print(f"permutation-null AUC (mean of 3) = {np.mean(null):.3f}")

    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
