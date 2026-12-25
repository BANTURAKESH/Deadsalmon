"""Estimate the AUC for predicting `outcome` from gene expression in NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The samples come from several brain regions, and the same person can contribute
more than one of them, but the file has no donor column. Splitting samples at
random puts the same person in training and test, and the model then scores well
by recognising people. So we (1) infer donors from expression, without using the
outcome, and (2) cross-validate with every inferred donor kept in a single fold.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

N_PCS = 10          # broad shared variation (cell mix, quality, sex) removed before matching
SAME_DONOR_R = 0.2  # valley between unrelated pairs (r ~ 0) and same-donor pairs (r ~ 0.4)
N_FOLDS = 5
N_REPEATS = 6


def load(path):
    d = pd.read_csv(path)
    X = d[[c for c in d.columns if c.startswith("gene_")]].astype(float)
    X = X.fillna(X.median()).fillna(0.0).to_numpy()
    return X, d["outcome"].to_numpy().astype(int)


def infer_donors(X):
    """Group samples whose person-specific expression matches. Never sees the outcome."""
    Z = X - X.mean(0)
    sd = Z.std(0)
    Z = Z[:, sd > 0] / sd[sd > 0]
    u, s, vt = np.linalg.svd(Z, full_matrices=False)
    k = min(N_PCS, len(s) // 4)
    R = np.corrcoef(Z - (u[:, :k] * s[:k]) @ vt[:k])
    D = np.clip(1 - R, 0, 2)
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    return fcluster(linkage(squareform(D, checks=False), "average"),
                    1 - SAME_DONOR_R, "distance")


def fit_predict(Xtr, ytr, Xte, seed=0, n_jobs=-1):
    """Fixed ensemble (linear, kernel, trees); nothing is tuned on the outcome."""
    sc = StandardScaler().fit(Xtr)
    A, B = sc.transform(Xtr), sc.transform(Xte)
    total = np.zeros(len(Xte))
    for m in (LogisticRegression(C=1e-3, max_iter=2000), SVC(),
              ExtraTreesClassifier(200, min_samples_leaf=3, n_jobs=n_jobs, random_state=seed)):
        m.fit(A, ytr)
        p = m.decision_function(B) if hasattr(m, "decision_function") else m.predict_proba(B)[:, 1]
        total += (p - p.mean()) / (p.std() + 1e-12)
    return total


def grouped_auc(X, y, groups, repeats=N_REPEATS, n_jobs=-1):
    """Mean within-fold AUC over repeated donor-grouped cross-validation."""
    aucs = []
    for r in range(repeats):
        cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=r)
        for tr, te in cv.split(X, y, groups):
            if len(set(y[te])) == 2 and len(set(y[tr])) == 2:
                aucs.append(roc_auc_score(y[te], fit_predict(X[tr], y[tr], X[te], r, n_jobs)))
    return float(np.mean(aucs))


def main():
    X, y = load(sys.argv[1])
    groups = infer_donors(X)
    auc = grouped_auc(X, y, groups)
    print(f"{len(y)} samples, {len(set(groups))} inferred donors, grouped-CV AUC {auc:.3f}")
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main()
