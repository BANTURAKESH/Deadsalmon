"""Predict the genetic-condition outcome from brain-protein profiles, with an
honest (individual-level) AUC estimate.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Steps
1. Read the raw CSV (sample_id, outcome, feature_* columns).
2. Log-transform features (non-positive values -> missing), then remove each
   row's overall scale, and the shared profile common to all rows.
3. Recover individuals. Rows from the same mouse have near-identical protein
   profiles (correlation > 0.9 after step 2), so rows are linked when their
   correlation exceeds THRESH and connected components are the groups. Linking
   errs toward merging: keeping a mouse's rows together matters more than
   having many small groups.
4. Estimate out-of-sample AUC with group k-fold CV (all rows of a mouse stay
   in the same fold), repeated over several random group-to-fold assignments.
   A plain random split would leak the same mouse into train and test and
   inflate the AUC to near 1.0.
5. Write {"auc": <mean out-of-fold AUC>} to OUTPUT.json.
"""
import sys
import json
import warnings

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

THRESH = 0.9      # row-profile correlation above which two rows share a mouse
N_SPLITS = 5      # folds for group CV
N_REPEATS = 10    # repeated random group-to-fold assignments
SEED = 0


def load(path):
    df = pd.read_csv(path)
    feats = [c for c in df.columns if c.startswith("feature_")]
    X = df[feats].apply(pd.to_numeric, errors="coerce").values.astype(float)
    y = df["outcome"].astype(int).values
    return X, y


def row_profiles(X):
    """Log scale, remove each row's mean, then the shared feature profile."""
    with np.errstate(divide="ignore", invalid="ignore"):
        L = np.log(np.where(X > 0, X, np.nan))
    Z = L - np.nanmean(L, axis=1, keepdims=True)
    Z = Z - np.nanmean(Z, axis=0, keepdims=True)
    return Z


def find_individuals(Z):
    """Connected components of the row-correlation graph (pairwise on co-observed features)."""
    M = (~np.isnan(Z)).astype(float)
    Zf = np.where(np.isnan(Z), 0.0, Z)
    num = Zf @ Zf.T                      # sum over co-observed features of Za*Zb
    # Na[a,b] = sum over co-observed features of Za^2; the other norm is Na.T
    Na = ((Zf ** 2) * M) @ M.T
    corr = num / np.sqrt(np.maximum(Na * Na.T, 1e-12))
    np.fill_diagonal(corr, 0.0)
    adj = csr_matrix(corr > THRESH)
    n_groups, groups = connected_components(adj, directed=False)
    return n_groups, groups


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=2000),
    )


def group_cv_auc(X, y, groups):
    rng = np.random.default_rng(SEED)
    n_groups = groups.max() + 1
    aucs = []
    for _ in range(N_REPEATS):
        # random relabelling of groups so folds differ across repeats
        perm = rng.permutation(n_groups)
        shuffled = perm[groups]
        for tr, te in GroupKFold(n_splits=N_SPLITS).split(X, y, shuffled):
            if len(np.unique(y[te])) < 2:
                continue
            m = make_model().fit(X[tr], y[tr])
            aucs.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
    return float(np.mean(aucs)), len(aucs)


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    in_path, out_path = sys.argv[1], sys.argv[2]

    X_raw, y = load(in_path)
    Z = row_profiles(X_raw)
    n_groups, groups = find_individuals(Z)
    print(f"rows={len(y)} outcome_1={int(y.sum())} individuals(groups)={n_groups}")

    # classifier input: row-scale-normalised log protein levels
    X = Z
    auc, n_folds = group_cv_auc(X, y, groups)
    print(f"group-CV AUC={auc:.4f} over {n_folds} test folds")

    with open(out_path, "w") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    main()
