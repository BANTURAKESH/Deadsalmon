"""Estimate the AUC for predicting `outcome` from gene expression in NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Patients contribute several samples, so folds are split by patient: no patient is
ever in both training and test data. Every data-dependent step (scaling, PCA, gene
selection) is fitted inside the training fold. The model is fixed in advance, so
there is no tuning or model picking that could inflate the estimate.

Model: average of the standardised scores of two logistic regressions,
  dense  - ridge on all genes (diffuse signal)
  sparse - ridge on the 30 genes with the largest t statistic, after removing the
           leading principal components (few-gene signal hidden by broad variation)
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

N_SPLITS, N_REPEATS, N_TOP, N_NUISANCE = 5, 10, 30, 5


def load(path):
    df = pd.read_csv(path).dropna(subset=["outcome", "patient_id"])
    genes = [c for c in df.columns if c.startswith("gene_")]
    X = df[genes].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    return X, df["outcome"].to_numpy().astype(int), pd.factorize(df["patient_id"])[0]


def patient_weights(groups):
    """Each patient counts once, however many samples they gave."""
    return 1.0 / np.bincount(groups)[groups]


def logit_scores(A, y, w, B, C):
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=2000)
    m.fit(A, y, sample_weight=w)
    a = m.decision_function(A)
    return (m.decision_function(B) - a.mean()) / (a.std() + 1e-12)


def fit_predict(Xtr, ytr, wtr, Xte):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # all-missing genes
        med = np.nan_to_num(np.nanmedian(Xtr, axis=0))
    Xtr = np.where(np.isnan(Xtr), med, Xtr)
    Xte = np.where(np.isnan(Xte), med, Xte)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    keep = sd > 1e-9
    A, B = ((M[:, keep] - mu[keep]) / sd[keep] for M in (Xtr, Xte))

    # Ridge on all genes is equivalent to ridge on all PC scores (much faster).
    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    PA, PB = A @ Vt.T, B @ Vt.T
    scale = np.sqrt(A.shape[1])
    dense = logit_scores(PA / scale, ytr, wtr, PB / scale, C=1.0)

    k = N_NUISANCE
    RA, RB = A - PA[:, :k] @ Vt[:k], B - PB[:, :k] @ Vt[:k]
    rs = RA.std(0) + 1e-9
    RA, RB = RA / rs, RB / rs
    w1, w0 = wtr * (ytr == 1), wtr * (ytr == 0)
    m1, m0 = w1 @ RA / w1.sum(), w0 @ RA / w0.sum()
    v1, v0 = w1 @ (RA - m1) ** 2 / w1.sum(), w0 @ (RA - m0) ** 2 / w0.sum()
    t = np.abs(m1 - m0) / np.sqrt(v1 / w1.sum() + v0 / w0.sum() + 1e-12)
    top = np.argsort(-t)[:N_TOP]
    sparse = logit_scores(RA[:, top], ytr, wtr, RB[:, top], C=0.1)
    return {"dense": dense, "sparse": sparse, "ensemble": (dense + sparse) / 2}


def cv_auc(X, y, groups, repeats=N_REPEATS):
    """Mean held-out AUC over folds and repeats, each patient weighted equally."""
    w = patient_weights(groups)
    per_class = min(len(np.unique(groups[y == c])) for c in (0, 1))
    splits = max(2, min(N_SPLITS, per_class))
    aucs = {}
    for r in range(repeats):
        cv = StratifiedGroupKFold(splits, shuffle=True, random_state=r)
        for tr, te in cv.split(X, y, groups):
            if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
                continue
            for name, s in fit_predict(X[tr], y[tr], w[tr], X[te]).items():
                aucs.setdefault(name, []).append(
                    roc_auc_score(y[te], s, sample_weight=w[te]))
    return {name: float(np.mean(v)) for name, v in aucs.items()}


def main():
    X, y, groups = load(sys.argv[1])
    res = cv_auc(X, y, groups)
    print({k: round(v, 3) for k, v in res.items()})
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": round(res["ensemble"], 4)}, f)


if __name__ == "__main__":
    main()
