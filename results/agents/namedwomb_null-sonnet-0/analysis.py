"""Does gene expression predict the complication in NEW patients?

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The outcome belongs to the patient, not the cell, so the patient is the unit throughout:
cells are averaged into one profile per patient, whole patients are held out, and the AUC
ranks patients. The model (ridge on all genes, fixed penalty) is chosen in advance, so
nothing is tuned or selected on the held-out patients.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

SEED = 0
N_REPEATS = 20   # random patient splits averaged for the AUC
N_PERM = 1000    # label shuffles for the permutation test


def load(path):
    df = pd.read_csv(path)
    genes = [c for c in df.columns if c.startswith("gene_")]
    if df[["patient_id", "outcome"]].isna().any().any():
        raise ValueError("missing patient_id or outcome")
    by_patient = df.groupby("patient_id", sort=True)
    if (by_patient["outcome"].nunique() != 1).any():
        raise ValueError("outcome differs between cells of one patient")
    X = by_patient[genes].mean()
    y = by_patient["outcome"].first().to_numpy().astype(int)
    return X.fillna(0).to_numpy(float), y


def fit_predict(X_train, y_train, X_test):
    mean, sd = X_train.mean(0), X_train.std(0)
    sd[sd == 0] = 1
    A, B = (X_train - mean) / sd, (X_test - mean) / sd
    # dual form of ridge regression, penalty = number of genes
    K = A @ A.T + A.shape[1] * np.eye(len(A))
    alpha = np.linalg.solve(K, y_train - y_train.mean())
    return B @ (A.T @ alpha) + y_train.mean()


def cv_auc(X, y, n_repeats):
    n_splits = min(5, np.bincount(y, minlength=2).min())
    if n_splits < 2:
        raise ValueError("need at least 2 patients in each outcome class")
    aucs = []
    for r in range(n_repeats):
        pred = np.empty(len(y))
        cv = StratifiedKFold(n_splits, shuffle=True, random_state=SEED + r)
        for train, test in cv.split(X, y):
            pred[test] = fit_predict(X[train], y[train], X[test])
        aucs.append(roc_auc_score(y, pred))
    return float(np.mean(aucs))


def main(input_path, output_path):
    X, y = load(input_path)
    auc = cv_auc(X, y, N_REPEATS)

    # Permutation test: the same pipeline on shuffled patient labels.
    rng = np.random.default_rng(SEED)
    n_rep = 5
    observed = cv_auc(X, y, n_rep)
    null = np.array([cv_auc(X, rng.permutation(y), n_rep) for _ in range(N_PERM)])
    p = (1 + (null >= observed - 1e-12).sum()) / (1 + N_PERM)

    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
    low, high = np.quantile(null, [0.025, 0.975])
    print(f"patients={len(y)} positive={y.sum()} AUC={auc:.3f} "
          f"permutation_p={p:.3f} null_95={low:.2f}-{high:.2f}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
