"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Predict `outcome` from gene_* and estimate the AUC on NEW PATIENTS.
Several rows (brain regions) can come from one person without any column saying so.
People are inferred from expression alone (never from `outcome`), using genes that
are stable within a person (genotype-/sex-driven), and every person's rows are kept
in a single cross-validation fold. All model preprocessing is fitted in training folds.
"""
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_FOLDS, N_REPEATS = 5, 20


def zscore(M):
    return (M - M.mean(0)) / (M.std(0) + 1e-9)


def corr(M):
    C = np.corrcoef(M)
    np.fill_diagonal(C, -1)
    return C


def infer_people(X, n_pc=10, n_iter=4, n_genes=200, min_corr=0.45):
    """Label-free person ids: rows whose individual-specific genes correlate."""
    Z = zscore(X)
    Z = Z[:, X.std(0) > 0]
    U, S, V = np.linalg.svd(Z, full_matrices=False)
    k = min(n_pc, len(S) // 4)
    # start: similarity once the broad (tissue quality / cell mix) axes are removed
    C = corr(zscore(Z - (U[:, :k] * S[:k]) @ V[:k]))
    G = np.abs(np.corrcoef(Z.T))
    for _ in range(n_iter):
        nn = C.argmax(1)
        a = np.where(nn[nn] == np.arange(len(nn)))[0]
        a = a[a < nn[a]]
        b = nn[a]
        keep = C[a, b] >= np.median(C[a, b])
        a, b = a[keep], b[keep]
        icc = 1 - ((Z[a] - Z[b]) ** 2).mean(0) / 2  # within-person stability
        sel = []
        for j in np.argsort(-icc):  # stable genes, not redundant with each other
            if not sel or G[j, sel].max() < 0.6:
                sel.append(j)
            if len(sel) == n_genes:
                break
        C = corr(Z[:, sel])
    D = 1 - (C + C.T) / 2
    np.fill_diagonal(D, 0)
    return fcluster(linkage(squareform(D, checks=False), "average"),
                    1 - min_corr, "distance")


def make_model():
    # fixed in advance, not tuned on the CV result
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=1e-3, max_iter=2000))


def cv_auc(X, y, groups, model=make_model, repeats=N_REPEATS):
    """Mean held-out-fold AUC per sample, over repeated person-grouped CV."""
    out = []
    for r in range(repeats):
        cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=r)
        fold = []
        for tr, te in cv.split(X, y, groups):
            if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
                continue
            p = model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            fold.append(roc_auc_score(y[te], p))
        if fold:
            out.append(np.mean(fold))
    return float(np.mean(out))


def load(path):
    d = pd.read_csv(path)
    X = d[[c for c in d.columns if c.startswith("gene_")]].to_numpy(float)
    return X, d["outcome"].to_numpy(int)


def main(inp, outp):
    X, y = load(inp)
    people = infer_people(SimpleImputer(strategy="median").fit_transform(X))
    auc = cv_auc(X, y, people)
    print(f"{len(y)} samples, {len(np.unique(people))} inferred people, AUC {auc:.3f}")
    with open(outp, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
