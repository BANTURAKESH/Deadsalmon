"""Predict `outcome` from gene expression and estimate AUC on NEW PATIENTS.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The data has one row per sample, not per patient, and no patient ID. Samples from
one person have similar expression profiles, so a random split lets a model
recognise people instead of the disease. We therefore infer who is who from the
expression values alone (outcome is never used for this) and keep all samples of
an inferred person in the same cross-validation fold.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

N_REPEATS = 5


def load(path):
    d = pd.read_csv(path)
    d = d[d["outcome"].notna()]
    X = d[[c for c in d.columns if c.startswith("gene_")]].to_numpy(float)
    if np.isnan(X).any():  # gene medians; uses no outcome information
        med = np.nan_to_num(np.nanmedian(X, axis=0))
        X = np.where(np.isnan(X), med, X)
    return X, d["outcome"].to_numpy(int)


def infer_patients(X):
    """Cluster samples whose profiles are unusually similar.

    The strongest principal components (broad co-expression shared by many
    people) are removed first. Pairs far above the bulk of residual correlations
    (median + 4 robust SD) are treated as the same person.
    """
    n = len(X)
    sd = X.std(0)
    Z = (X[:, sd > 0] - X[:, sd > 0].mean(0)) / sd[sd > 0]
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    k = min(10, n // 10)
    C = np.corrcoef((U[:, k:] * s[k:]) @ Vt[k:])
    u = C[np.triu_indices(n, 1)]
    med = np.median(u)
    threshold = med + 4 * 1.4826 * np.median(np.abs(u - med))
    D = np.clip(1 - (C + C.T) / 2, 0, None)
    np.fill_diagonal(D, 0)
    tree = linkage(squareform(D, checks=False), "average")
    return fcluster(tree, 1 - threshold, "distance")


def models():
    """Fixed in advance and averaged, so no model is picked by its CV score."""
    return [
        make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=5000)),
        make_pipeline(StandardScaler(), SelectKBest(f_classif, k=50),
                      LogisticRegression(C=0.1, max_iter=5000)),
        make_pipeline(StandardScaler(), SVC(C=3)),
        RandomForestClassifier(n_estimators=200, random_state=0),
    ]


def percentile_of(train_scores, test_scores):
    """Put a model's scores on a 0-1 scale using its training scores only."""
    ref = np.sort(train_scores)
    return np.searchsorted(ref, test_scores) / len(ref)


def cross_validate(X, y, groups):
    """Return out-of-fold ensemble predictions, one row per repeat."""
    n_splits = min(5, *[len(np.unique(groups[y == c])) for c in (0, 1)])
    preds = np.zeros((N_REPEATS, len(y)))
    for r in range(N_REPEATS):
        cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=r)
        for tr, te in cv.split(X, y, groups):
            for m in models():
                m.fit(X[tr], y[tr])
                score = m.decision_function if hasattr(m, "decision_function") \
                    else lambda A, m=m: m.predict_proba(A)[:, 1]
                preds[r, te] += percentile_of(score(X[tr]), score(X[te])) / 4
    return preds


def main(input_path, output_path):
    X, y = load(input_path)
    groups = infer_patients(X)
    preds = cross_validate(X, y, groups)
    auc = float(np.mean([roc_auc_score(y, p) for p in preds]))
    sizes = np.bincount(np.bincount(groups)[1:])
    print(f"{len(y)} samples, {len(np.unique(groups))} inferred patients "
          f"(patients by sample count: { {i: int(v) for i, v in enumerate(sizes) if v} })")
    print(f"patient-grouped CV AUC: {auc:.3f}")
    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
