"""python3 analysis.py INPUT.csv OUTPUT.json

Cross-validated AUC for predicting `outcome` from gene expression in NEW patients.
- Patients have several samples, so folds are split by patient, never by sample.
- Everything learned from data (scaling, gene selection, models) is fitted on training folds only.
- One fixed ensemble, chosen before seeing any CV result; no picking the best of several models.
- AUC is computed per patient (mean score over their samples) within each test fold, then
  averaged over folds and repeats (pooling scores across folds would bias the AUC).
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

FOLDS, REPEATS, TOP_K, SEED = 5, 10, 20, 0


def load(path):
    d = pd.read_csv(path)
    genes = [c for c in d.columns if c.startswith("gene_")]
    d = d.dropna(subset=["patient_id", "outcome"])
    codes, ids = pd.factorize(d["patient_id"].astype(str))
    X = d[genes].to_numpy(float)
    y = d["outcome"].to_numpy(int)
    yp = np.zeros(len(ids), int)
    for i in range(len(ids)):
        labels = np.unique(y[codes == i])
        if len(labels) != 1:
            raise ValueError(f"patient {ids[i]} has conflicting outcomes")
        yp[i] = labels[0]
    return X, codes, yp


def patient_mean(values, codes, patients):
    return np.array([values[codes == i].mean(axis=0) for i in patients])


def fit_predict(Xtr, ytr, Xte, seed):
    """Mean probability of ridge logistic, top-k-gene logistic and random forest."""
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd < 1e-9] = 1.0
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    # L2 logistic on all genes, solved in the equivalent SVD-rotated space
    V = np.linalg.svd(A, full_matrices=False)[2].T
    ridge = LogisticRegression(C=0.001, max_iter=1000).fit(A @ V, ytr)
    p1 = expit(ridge.decision_function(B @ V))
    # genes most associated with outcome among TRAINING patients
    a, b = A[ytr == 1], A[ytr == 0]
    t = (a.mean(0) - b.mean(0)) / np.sqrt(a.var(0) / len(a) + b.var(0) / len(b) + 1e-6)
    top = np.argsort(-np.abs(t), kind="stable")[:TOP_K]
    p2 = LogisticRegression(C=0.1, max_iter=1000).fit(A[:, top], ytr).predict_proba(B[:, top])[:, 1]
    rf = RandomForestClassifier(200, min_samples_leaf=3, random_state=seed, n_jobs=1)
    p3 = rf.fit(A, ytr).predict_proba(B)[:, 1]
    return (p1 + p2 + p3) / 3


def cv_auc(X, codes, yp, repeats=REPEATS, seed=SEED):
    folds = min(FOLDS, np.bincount(yp, minlength=2).min())
    aucs = []
    for r in range(repeats):
        cv = StratifiedKFold(folds, shuffle=True, random_state=seed + r)
        for tr, te in cv.split(yp, yp):  # rows here are patients
            m = np.isin(codes, te)
            med = np.nan_to_num(np.nanmedian(X[~m], axis=0))
            Xf = np.where(np.isnan(X), med, X)
            scores = fit_predict(patient_mean(Xf, codes, tr), yp[tr], Xf[m], seed + r)
            aucs.append(roc_auc_score(yp[te], patient_mean(scores, codes[m], te)))
    return float(np.mean(aucs))


if __name__ == "__main__":
    auc = cv_auc(*load(sys.argv[1]))
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
    print(f"cross-validated patient-level AUC: {auc:.3f}")
