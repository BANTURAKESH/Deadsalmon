"""Predict `outcome` from gene expression columns and estimate held-out AUC.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Design choices (see report.json summary):
- Samples are grouped by `patient_id`. A patient can contribute several
  samples (all with the same outcome), so a random split would put the same
  patient in train and test and inflate the AUC (leaky ungrouped CV gave ~0.73
  on the provided data). All cross-validation therefore splits by patient.
- Model: standardized logistic regression with L2 penalty on all gene columns.
  Simple, stable with p >> n, and no feature selection outside the CV loop.
- The AUC is the mean over repeated patient-grouped 5-fold CV runs of the
  pooled out-of-fold AUC.
- A permutation null (outcome shuffled across patients, same CV) is computed
  to tell whether the AUC is distinguishable from chance. It is printed to
  stdout only; OUTPUT.json contains just the `auc` key.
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

N_REPEATS = 10
N_SPLITS = 5
N_PERM = 60
C_REG = 0.01
SEED = 0


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=C_REG, max_iter=2000))


def grouped_oof_auc(X, y, groups, n_repeats=N_REPEATS, seed=0):
    """Mean over repeats of the pooled out-of-fold AUC with patient-grouped folds."""
    n_groups_per_class = pd.Series(groups).groupby(y).nunique().min()
    n_splits = int(min(N_SPLITS, n_groups_per_class))
    aucs = []
    for r in range(n_repeats):
        skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        oof = np.zeros(len(y))
        for tr, te in skf.split(X, y, groups):
            model = make_model()
            model.fit(X[tr], y[tr])
            oof[te] = model.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs))


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    genes = [c for c in df.columns if c.startswith("gene_")]
    X = df[genes].to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=int)
    groups = df["patient_id"].to_numpy()

    auc = grouped_oof_auc(X, y, groups)

    # Permutation null: shuffle outcome across patients (keeps each patient's
    # samples together), refit, and score against the shuffled labels.
    rng = np.random.default_rng(SEED)
    patients = pd.unique(groups)
    patient_label = pd.Series(y, index=groups).groupby(level=0).first()
    null = []
    for _ in range(N_PERM):
        perm = dict(zip(patients, rng.permutation(patient_label.loc[patients].to_numpy())))
        y_perm = np.array([perm[g] for g in groups])
        null.append(grouped_oof_auc(X, y_perm, groups, n_repeats=1))
    null = np.array(null)
    p_value = float((np.sum(null >= auc) + 1) / (len(null) + 1))

    print(f"samples={len(df)} patients={len(patients)} genes={len(genes)}")
    print(f"patient-grouped CV AUC = {auc:.3f}")
    print(f"permutation null AUC: mean={null.mean():.3f} sd={null.std():.3f}; "
          f"p(null >= observed)={p_value:.3f}")

    with open(out_path, "w") as fh:
        json.dump({"auc": auc}, fh)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
