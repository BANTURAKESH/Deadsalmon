"""Predict a patient-level complication from single-cell gene expression.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The outcome belongs to the patient, not the cell, so cells are averaged into one
profile per patient before any modelling. The reported AUC is therefore a
patient-level AUC on patients the model has not seen. Model settings are fixed in
advance (nothing is tuned on the data), and scaling is fitted on training folds only.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_REPEATS = 50          # repeats of cross-validation for the reported AUC
N_PERMUTATIONS = 200    # label shuffles for the p-value
N_REPEATS_PERM = 5      # repeats used inside the permutation test


def load_patients(path):
    data = pd.read_csv(path)
    genes = [c for c in data.columns if c.startswith("gene_")]
    grouped = data.groupby("patient_id", sort=True)
    if (grouped["outcome"].nunique() != 1).any():
        raise ValueError("outcome differs between cells of the same patient")
    X = grouped[genes].mean().fillna(0.0).to_numpy()
    y = grouped["outcome"].first().to_numpy().astype(int)
    return X, y


def cv_auc(X, y, n_repeats):
    """Mean out-of-fold patient-level AUC over repeated stratified k-fold."""
    n_splits = min(5, np.bincount(y, minlength=2).min())
    aucs = []
    for seed in range(n_repeats):
        pred = np.zeros(len(y))
        cv = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
        for train, test in cv.split(X, y):
            # Strong L2 penalty: far more genes than patients.
            model = make_pipeline(StandardScaler(),
                                  LogisticRegression(C=1e-3, max_iter=5000))
            model.fit(X[train], y[train])
            pred[test] = model.predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y, pred))
    return float(np.mean(aucs))


def main(input_path, output_path):
    X, y = load_patients(input_path)
    if np.bincount(y, minlength=2).min() < 2:
        raise ValueError("need at least 2 patients in each outcome class")

    auc = cv_auc(X, y, N_REPEATS)
    with open(output_path, "w") as f:
        json.dump({"auc": auc}, f)

    rng = np.random.default_rng(0)
    observed = cv_auc(X, y, N_REPEATS_PERM)
    null = np.array([cv_auc(X, rng.permutation(y), N_REPEATS_PERM)
                     for _ in range(N_PERMUTATIONS)])
    p = (1 + (null >= observed).sum()) / (1 + len(null))
    print(f"patients={len(y)} positive={y.sum()} auc={auc:.3f} "
          f"permutation_p={p:.3f} null_95th_percentile={np.quantile(null, .95):.3f}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
