"""Predict `outcome` from blood-chemistry features and estimate AUC on new people.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Steps
1. Load the raw CSV. Feature columns are every column whose name starts with "feature".
2. Undetected values (0) are replaced by a value just below the detected minimum of
   that feature, so "not detected" stays a low level instead of being mixed into the
   log2 scale.
3. Repeat donors: rows can come from the same person without any ID column. Rows are
   linked when their residual profiles (after removing the top 10 principal components,
   which carry batch/population structure) correlate above a threshold derived from a
   column-shuffled null. Linked rows form groups that always stay in the same CV fold.
4. Model: standardized L2 logistic regression on all features, evaluated with repeated
   StratifiedGroupKFold. The reported AUC is the pooled out-of-fold AUC, averaged over
   repeats, i.e. an estimate for people the model has never seen.
5. Signal check: a permutation test that shuffles outcome labels and reruns the same
   grouped CV, giving a p-value for "better than chance".
Diagnostics go to stdout; OUTPUT.json only gets {"auc": ...}.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

N_REPEATS = 5        # repeated grouped CV for the AUC estimate
N_PERM = 100         # label permutations for the signal test
N_PCS_REMOVED = 10   # principal components removed before matching repeat donors
C_REG = 0.01         # logistic regression inverse regularization strength
MIN_THRESHOLD = 0.30 # floor on the repeat-donor correlation threshold


def load(path):
    df = pd.read_csv(path)
    feat_cols = [c for c in df.columns if c.startswith("feature")]
    X = df[feat_cols].to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=int)
    return df, X, y


def undetected_to_below_min(X):
    X = X.copy()
    for k in range(X.shape[1]):
        col = X[:, k]
        detected = col[col > 0]
        if detected.size:
            X[col == 0, k] = detected.min() - 1.0
    return X


def residual_similarity(X):
    """Row-by-row correlation of residual profiles (batch/population structure removed)."""
    keep = (X > 0).mean(0) > 0.9
    Y = X[:, keep].copy()
    for k in range(Y.shape[1]):
        col = Y[:, k]
        Y[col == 0, k] = np.median(col[col > 0]) if (col > 0).any() else 0.0
    Z = (Y - Y.mean(0)) / (Y.std(0) + 1e-9)
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    k = min(N_PCS_REMOVED, len(S) - 1)
    R = Z - (U[:, :k] * S[:k]) @ Vt[:k]
    R /= np.linalg.norm(R, axis=1, keepdims=True) + 1e-12
    C = R @ R.T
    np.fill_diagonal(C, -1.0)
    return C


def repeat_donor_groups(X):
    C = residual_similarity(X)
    # Null: shuffle each feature independently, which destroys person-level structure.
    rng = np.random.default_rng(0)
    Xs = X.copy()
    for k in range(Xs.shape[1]):
        rng.shuffle(Xs[:, k])
    null_max = residual_similarity(Xs).max()
    threshold = max(MIN_THRESHOLD, null_max + 0.10)
    n_components, groups = connected_components(csr_matrix(C > threshold), directed=False)
    sizes = np.bincount(groups)
    print(f"repeat-donor threshold={threshold:.3f} (shuffled max={null_max:.3f}); "
          f"groups={n_components}, multi-row groups={(sizes > 1).sum()}, "
          f"rows in multi-row groups={sizes[sizes > 1].sum()}")
    return groups


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=C_REG, max_iter=5000))


def grouped_cv_auc(X, y, groups, seeds):
    aucs = []
    for seed in seeds:
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        proba = cross_val_predict(make_model(), X, y, cv=cv, groups=groups,
                                  method="predict_proba")[:, 1]
        aucs.append(roc_auc_score(y, proba))
    return np.array(aucs)


def main(input_path, output_path):
    df, X_raw, y = load(input_path)
    if len(np.unique(y)) < 2:
        raise ValueError("outcome has only one class")
    X = undetected_to_below_min(X_raw)
    groups = repeat_donor_groups(X_raw)

    aucs = grouped_cv_auc(X, y, groups, seeds=range(N_REPEATS))
    auc = float(aucs.mean())
    print(f"rows={len(y)} features={X.shape[1]} positives={int(y.sum())}")
    print(f"grouped CV AUC = {auc:.4f} (sd over repeats {aucs.std():.4f})")

    rng = np.random.default_rng(12345)
    null = np.array([
        grouped_cv_auc(X, rng.permutation(y), groups, seeds=[0])[0]
        for _ in range(N_PERM)
    ])
    p_value = (1 + np.sum(null >= auc)) / (1 + N_PERM)
    print(f"permutation null AUC mean={null.mean():.4f}, 95th pct={np.percentile(null, 95):.4f}, "
          f"p={p_value:.3f}")

    with open(output_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
