"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Predict `outcome` from gene expression and estimate the AUC on NEW individuals.

No column identifies the person, so samples from one individual are inferred from
expression similarity (labels are never used for this) and are always kept in the
same cross-validation fold.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

N_COMPONENTS = 10      # shared (cell mix / quality) components removed before matching
Z_LINK = 4.5           # robust SDs above the median correlation to call "same person"
MIN_LINK = 0.25
N_REPEATS = 10
C_GRID = [1e-4, 1e-3, 1e-2]


def infer_individuals(X):
    """Group samples whose residual expression profiles are unusually similar."""
    sd = X.std(0)
    Z = (X[:, sd > 0] - X[:, sd > 0].mean(0)) / sd[sd > 0]
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    k = min(N_COMPONENTS, len(X) // 10)
    C = np.corrcoef((U[:, k:] * s[k:]) @ Vt[k:])
    u = C[np.triu_indices(len(X), 1)]
    med = np.median(u)
    threshold = max(MIN_LINK, med + Z_LINK * 1.4826 * np.median(np.abs(u - med)))
    A = C > threshold
    np.fill_diagonal(A, False)
    return connected_components(A, directed=False)[1], threshold


def fit_predict(X, y, train, test, C):
    mu, sd = X[train].mean(0), X[train].std(0)
    sd[sd == 0] = 1
    model = LogisticRegression(C=C, max_iter=5000)
    model.fit((X[train] - mu) / sd, y[train])
    return model.decision_function((X[test] - mu) / sd)


def choose_c(X, y, groups, train, seed):
    """Inner grouped CV, so the penalty is never tuned on the outer test fold."""
    cv = StratifiedGroupKFold(3, shuffle=True, random_state=seed)
    scores = np.zeros(len(C_GRID))
    for a, b in cv.split(X[train], y[train], groups[train]):
        tr, te = train[a], train[b]
        if len(set(y[tr])) < 2 or len(set(y[te])) < 2:
            continue
        for i, C in enumerate(C_GRID):
            scores[i] += roc_auc_score(y[te], fit_predict(X, y, tr, te, C))
    return C_GRID[int(np.argmax(scores))]


def cross_validated_auc(X, y, groups):
    aucs = []
    for seed in range(N_REPEATS):
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        prob = np.full(len(y), np.nan)
        for train, test in cv.split(X, y, groups):
            C = choose_c(X, y, groups, train, seed)
            prob[test] = 1 / (1 + np.exp(-fit_predict(X, y, train, test, C)))
        aucs.append(roc_auc_score(y, prob))
    return float(np.mean(aucs)), float(np.std(aucs))


def load(path):
    df = pd.read_csv(path)
    genes = [c for c in df.columns if c.startswith("gene_")]
    X = df[genes].to_numpy(float)
    X = np.where(np.isnan(X), np.nan_to_num(np.nanmedian(X, axis=0)), X)
    return X, df["outcome"].to_numpy(int)


def main(inp, out):
    X, y = load(inp)
    groups, threshold = infer_individuals(X)
    auc, spread = cross_validated_auc(X, y, groups)
    print(f"{len(y)} samples, {groups.max() + 1} inferred individuals "
          f"(link threshold {threshold:.2f}); grouped CV AUC {auc:.3f} "
          f"(SD over repeats {spread:.3f})")
    with open(out, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
