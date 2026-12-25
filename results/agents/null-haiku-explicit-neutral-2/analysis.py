"""Predict `outcome` (disease progression) from gene expression and estimate AUC on new patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Design choices:
- Each patient contributes several samples with the same outcome, so the rows are not
  independent. All cross-validation is grouped by patient_id, so no patient is ever in
  both the training and the test fold. Row-level splitting would inflate the AUC.
- Feature selection (top-k ANOVA F-test on genes) and scaling are fit inside each training
  fold only, so no test-fold information leaks into the model.
- The reported AUC is the mean over repeated grouped 5-fold CV runs (out-of-fold
  predictions pooled over all samples in each run).
- A permutation test (patient-level labels shuffled) is printed to stdout as context for
  whether the AUC is distinguishable from chance. It is not written to the JSON.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

N_REPEATS = 10        # repeated grouped CV runs (different fold shuffles)
N_PERMUTATIONS = 200  # permutation-test size (diagnostic only)
TOP_K = 50            # genes kept per fold
C_REG = 0.1           # inverse L2 strength for logistic regression
SEED = 0


def make_model(k):
    return make_pipeline(
        StandardScaler(),
        SelectKBest(f_classif, k=k),
        LogisticRegression(C=C_REG, max_iter=5000),
    )


def n_splits_for(y, groups):
    # Patient-level class counts bound the number of stratified folds.
    per_patient = pd.Series(y).groupby(groups).first()
    return int(max(2, min(5, per_patient.value_counts().min())))


def grouped_cv_auc(X, y, groups, k, seed, n_splits):
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for tr, te in cv.split(X, y, groups):
        model = make_model(k)
        model.fit(X[tr], y[tr])
        oof[te] = model.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, oof)


def main(input_path, output_path):
    df = pd.read_csv(input_path)
    genes = [c for c in df.columns if c.startswith("gene_")]
    X = df[genes].to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=int)
    groups = df["patient_id"].to_numpy()
    k = min(TOP_K, len(genes))
    n_splits = n_splits_for(y, groups)

    aucs = [grouped_cv_auc(X, y, groups, k, seed, n_splits) for seed in range(N_REPEATS)]
    auc = float(np.mean(aucs))

    # Diagnostic: permute patient-level labels (keeps each patient's samples together).
    rng = np.random.default_rng(SEED)
    patients = pd.Series(y).groupby(groups).first()
    null = []
    for i in range(N_PERMUTATIONS):
        shuffled = dict(zip(patients.index, rng.permutation(patients.to_numpy())))
        y_perm = np.array([shuffled[g] for g in groups])
        null.append(grouped_cv_auc(X, y_perm, groups, k, i, n_splits))
    null = np.array(null)
    p_value = float((np.sum(null >= auc) + 1) / (N_PERMUTATIONS + 1))

    print(f"patients={len(patients)} samples={len(y)} genes={len(genes)} folds={n_splits}")
    print(f"grouped-CV AUC (mean of {N_REPEATS} runs) = {auc:.3f} (sd {np.std(aucs):.3f})")
    print(f"permutation null AUC 5/50/95% = {np.percentile(null, [5, 50, 95]).round(3).tolist()}")
    print(f"permutation p-value (AUC >= observed) = {p_value:.3f}")

    with open(output_path, "w") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
