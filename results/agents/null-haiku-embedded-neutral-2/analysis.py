"""Gene expression -> progression classifier with patient-grouped evaluation.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Each patient contributes several samples (sample_id like "S001-2" = patient S001,
sample 2), and outcome is constant within a patient. Random row-level CV would put
samples from the same patient in both train and test and grossly overstate accuracy,
so every split here holds out whole patients. The reported AUC is the pooled
out-of-fold AUC for new patients, averaged over repeated grouped splits.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

N_REPEATS = 5        # repeated grouped CV splits
N_FOLDS = 5          # folds per split (capped by the number of patients per class)
N_PERM = 200         # patient-level label permutations for the null distribution
C_REG = 0.1          # L2 strength of the logistic regression (standardised genes)
SEED = 0


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=C_REG, max_iter=5000))


def load(path):
    df = pd.read_csv(path)
    if "outcome" not in df.columns:
        raise ValueError("input has no 'outcome' column")
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    if not gene_cols:
        raise ValueError("input has no gene_* columns")
    X = df[gene_cols].to_numpy(dtype=float)
    y = df["outcome"].to_numpy().astype(int)
    if set(np.unique(y)) - {0, 1}:
        raise ValueError("outcome must be 0/1")
    ids = df["sample_id"].astype(str)
    groups = ids.str.split("-").str[0].to_numpy()  # patient = part before the dash
    return X, y, groups


def grouped_pooled_auc(X, y, groups, seed_base=0, repeats=N_REPEATS):
    """Mean over repeats of the pooled out-of-fold AUC, using patient-held-out folds."""
    n_pat_per_class = min(pd.Series(groups[y == c]).nunique() for c in (0, 1))
    n_folds = max(2, min(N_FOLDS, n_pat_per_class))
    aucs = []
    for r in range(repeats):
        cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed_base + r)
        oof = np.full(len(y), np.nan)
        for tr, te in cv.split(X, y, groups):
            m = make_model()
            m.fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs))


def permutation_p(X, y, groups, observed):
    """Shuffle outcomes across patients (keeping each patient's outcome intact) and
    rerun the same grouped evaluation to see how often chance reaches the observed AUC."""
    rng = np.random.default_rng(SEED)
    pats = pd.unique(groups)
    pat_label = pd.Series(y, index=groups).groupby(level=0).first()
    null = []
    for i in range(N_PERM):
        shuffled = dict(zip(pats, rng.permutation(pat_label.loc[pats].to_numpy())))
        y_perm = np.array([shuffled[g] for g in groups])
        null.append(grouped_pooled_auc(X, y_perm, groups, seed_base=i, repeats=1))
    null = np.array(null)
    p = (np.sum(null >= observed) + 1) / (len(null) + 1)
    return float(p), null


def naive_row_cv_auc(X, y):
    """Leaky row-level CV, reported only to show how much patient leakage inflates AUC."""
    aucs = []
    for r in range(N_REPEATS):
        cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=r)
        oof = np.full(len(y), np.nan)
        for tr, te in cv.split(X, y):
            m = make_model()
            m.fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs))


def main(in_path, out_path):
    X, y, groups = load(in_path)
    n_pat = len(pd.unique(groups))
    print(f"samples={len(y)} patients={n_pat} genes={X.shape[1]} "
          f"outcome_mean={y.mean():.3f}")

    auc = grouped_pooled_auc(X, y, groups)
    print(f"grouped (new-patient) AUC = {auc:.4f}")

    print(f"row-level CV AUC (leaky, for reference) = {naive_row_cv_auc(X, y):.4f}")

    p, null = permutation_p(X, y, groups, auc)
    print(f"permutation null AUC mean={null.mean():.4f} "
          f"5-95%=[{np.percentile(null, 5):.4f}, {np.percentile(null, 95):.4f}] p={p:.3f}")

    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
