"""Estimate the AUC for predicting `outcome` from gene expression in NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Files may hold several samples from the same patient without saying so. Such samples
correlate far above the background of unrelated pairs, so patients are inferred from
expression alone (never from outcome) and kept whole within cross-validation folds.
Model (fixed in advance, no tuning): L2-penalised linear classifier on all genes,
standardised within each training fold.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_SPLITS, N_REPEATS, N_PERM = 5, 20, 200


def infer_patients(X):
    """Cluster samples whose correlation is an extreme outlier versus typical pairs."""
    Z = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
    C = np.corrcoef(Z)
    c = C[np.triu_indices(len(C), 1)]
    med = np.median(c)
    cut = med + 6 * 1.4826 * np.median(np.abs(c - med))
    D = np.clip(1 - C, 0, None)
    np.fill_diagonal(D, 0)
    tree = linkage(squareform((D + D.T) / 2, checks=False), "average")
    return fcluster(tree, 1 - cut, "distance")


def make_model(n_genes):
    return make_pipeline(StandardScaler(), RidgeClassifier(alpha=float(n_genes)))


def cv_auc(X, y, groups, repeats, seed=0):
    """Mean held-out-fold AUC over repeated stratified, patient-grouped CV."""
    per_class = min(len(np.unique(groups[y == k])) for k in (0, 1))
    k = min(N_SPLITS, per_class)
    if k < 2:
        raise ValueError("Need at least two patients per outcome class")
    aucs = []
    for r in range(repeats):
        cv = StratifiedGroupKFold(k, shuffle=True, random_state=seed + r)
        for tr, te in cv.split(X, y, groups):
            if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
                continue
            m = make_model(X.shape[1]).fit(X[tr], y[tr])
            aucs.append(roc_auc_score(y[te], m.decision_function(X[te])))
    return float(np.mean(aucs))


def load(path):
    df = pd.read_csv(path)
    X = df[[c for c in df.columns if c.startswith("gene_")]]
    X = X.fillna(X.median()).to_numpy(float)
    return X, df["outcome"].to_numpy(int)


def permutation_test(X, y, groups, n_perm=N_PERM):
    """Shuffle outcome between patients; returns (p, null AUCs, observed AUC).

    Returns None if outcome varies within a patient. Not run by main().
    """
    ids, inv = np.unique(groups, return_inverse=True)
    lab = np.array([y[inv == i][0] for i in range(len(ids))])
    if not np.array_equal(lab[inv], y):
        return None
    rng = np.random.default_rng(0)
    obs = cv_auc(X, y, groups, 2)
    null = np.array([cv_auc(X, rng.permutation(lab)[inv], groups, 2, seed=100 * i)
                     for i in range(n_perm)])
    return (1 + np.sum(null >= obs)) / (1 + n_perm), null, obs


def main():
    X, y = load(sys.argv[1])
    groups = infer_patients(X)
    print(f"{len(y)} samples, {len(np.unique(groups))} inferred patients")
    auc = cv_auc(X, y, groups, N_REPEATS)
    print(f"patient-grouped CV AUC: {auc:.3f}")
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    main()
