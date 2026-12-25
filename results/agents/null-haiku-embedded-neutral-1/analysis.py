"""Predict `outcome` (disease progression) from gene expression.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Writes {"auc": <float>} to OUTPUT.json. The AUC is an out-of-sample estimate
from repeated, patient-grouped stratified 5-fold cross-validation.

Key design points:
- Samples are nested in patients (sample_id like "S001-3" -> patient "S001").
  Each patient has one outcome shared by all of their samples, so the effective
  sample size is the number of patients. All folds split by patient so no
  patient appears in both training and test data.
- Feature selection (ANOVA F-test, top k genes) and scaling are fitted inside
  each training fold, so no test information leaks into the model.
- A patient-level label permutation test estimates how often the same pipeline
  reaches the observed AUC by chance. It is printed to stdout, not written to
  the JSON file.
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

N_REPEATS = 10        # repeated grouped CV splits for the reported AUC
N_FOLDS = 5
N_PERMUTATIONS = 200  # label permutations for the p-value
TOP_K = 200           # genes kept by the in-fold univariate filter
C_REG = 0.1           # L2 strength of the logistic regression
SEED = 0


def load(path):
    df = pd.read_csv(path)
    if "outcome" not in df.columns:
        raise SystemExit("input has no 'outcome' column")
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    if not gene_cols:
        raise SystemExit("input has no gene_ columns")
    X = df[gene_cols].to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=int)
    if "sample_id" in df.columns:
        patient = df["sample_id"].astype(str).str.split("-").str[0].to_numpy()
    else:
        patient = np.arange(len(df)).astype(str)
    return X, y, patient


def make_model(n_features):
    k = min(TOP_K, n_features)
    return make_pipeline(
        StandardScaler(),
        SelectKBest(f_classif, k=k),
        LogisticRegression(C=C_REG, max_iter=5000),
    )


def grouped_cv_auc(X, y, groups, seed):
    """Pooled out-of-fold AUC for one grouped, stratified CV split."""
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for train, test in cv.split(X, y, groups):
        model = make_model(X.shape[1]).fit(X[train], y[train])
        oof[test] = model.predict_proba(X[test])[:, 1]
    return roc_auc_score(y, oof)


def permutation_p(X, y, patient, observed, rng):
    """Shuffle labels across patients (samples of one patient keep one label)."""
    patients, inverse = np.unique(patient, return_inverse=True)
    patient_label = np.zeros(len(patients), dtype=int)
    patient_label[inverse] = y
    null = np.empty(N_PERMUTATIONS)
    for i in range(N_PERMUTATIONS):
        shuffled = rng.permutation(patient_label)[inverse]
        null[i] = grouped_cv_auc(X, shuffled, patient, seed=SEED)
    p = (np.sum(null >= observed) + 1) / (N_PERMUTATIONS + 1)
    return p, null


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    in_path, out_path = sys.argv[1], sys.argv[2]

    X, y, patient = load(in_path)
    n_patients = len(np.unique(patient))
    print(f"samples={len(y)} patients={n_patients} features={X.shape[1]} "
          f"positive_rate={y.mean():.3f}")

    # Reported AUC: mean over repeated patient-grouped CV splits.
    aucs = [grouped_cv_auc(X, y, patient, seed=s) for s in range(N_REPEATS)]
    auc = float(np.mean(aucs))
    print(f"grouped CV AUC: mean={auc:.3f} sd={np.std(aucs):.3f} "
          f"(over {N_REPEATS} repeats)")

    # Significance: same statistic (single split, seed 0) under label permutation.
    observed_single = grouped_cv_auc(X, y, patient, seed=SEED)
    p, null = permutation_p(X, y, patient, observed_single,
                            np.random.default_rng(SEED))
    print(f"permutation: observed(seed0)={observed_single:.3f} "
          f"null mean={null.mean():.3f} null sd={null.std():.3f} p={p:.3f}")

    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
