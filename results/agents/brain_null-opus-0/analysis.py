"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Predict `outcome` from gene expression and estimate the AUC on NEW patients.

The file has no donor column, but samples come in small groups (about three
brain regions per donor) that share a donor-specific expression fingerprint.
Ordinary cross-validation puts the same donor in train and test and so rewards
recognising the donor. Here donors are inferred from expression alone (never
from `outcome`) and each inferred donor is kept entirely in one fold.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_PCS = 10        # broad shared variation (cell mix, quality) removed before matching
AVG_CORR = 0.20   # average-linkage cut on the residual correlation
PAIR_CORR = 0.30  # any pair above this is always kept together
FOLDS, REPEATS = 5, 20


def load(path):
    d = pd.read_csv(path)
    genes = [c for c in d.columns if c.startswith("gene_")]
    X = d[genes].astype(float)
    return X.fillna(X.median()).fillna(0).to_numpy(), d["outcome"].astype(int).to_numpy()


def infer_donors(X):
    Z = X - X.mean(0)
    sd = Z.std(0)
    Z = Z[:, sd > 0] / sd[sd > 0]
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    k = min(N_PCS, len(S) // 4)
    C = np.corrcoef(Z - (U[:, :k] * S[:k]) @ Vt[:k])
    D = np.clip(1 - C, 0, 2)
    np.fill_diagonal(D, 0)
    lab = fcluster(linkage(squareform(D, checks=False), "average"), 1 - AVG_CORR, "distance")
    # Err towards merging: a split donor leaks, a merged pair only costs a little data.
    return connected_components((lab[:, None] == lab[None, :]) | (C > PAIR_CORR))[1]


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000))


def grouped_auc(X, y, groups, repeats=REPEATS):
    """Mean held-out AUC over folds of repeated donor-grouped CV."""
    folds = min([FOLDS] + [len(np.unique(groups[y == c])) for c in (0, 1)])
    aucs = []
    for seed in range(repeats):
        cv = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
        for tr, te in cv.split(X, y, groups):
            if len(np.unique(y[te])) == 2 and len(np.unique(y[tr])) == 2:
                m = make_model().fit(X[tr], y[tr])
                aucs.append(roc_auc_score(y[te], m.decision_function(X[te])))
    return float(np.mean(aucs))


def main(src, dst):
    X, y = load(src)
    groups = infer_donors(X)
    auc = grouped_auc(X, y, groups)
    with open(dst, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
    print(f"{len(y)} samples, {groups.max() + 1} inferred donors, AUC {auc:.3f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
