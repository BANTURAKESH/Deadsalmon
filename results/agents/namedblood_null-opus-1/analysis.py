#!/usr/bin/env python3
"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC on NEW PATIENTS of a gene-expression classifier.

* Patients have several samples, so folds are split by patient: no patient is
  ever in both training and test data.
* Scaling, gene selection and fitting use the training fold only.
* The model is one pre-specified equal-weight blend; nothing is tuned or picked
  on the CV score, so the estimate carries no selection optimism.
* AUC is computed within each test fold and averaged (pooling scores across
  folds biases AUC downwards), over repeated random splits. Samples are weighted
  by 1/(samples of that patient), so every patient counts equally.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

N_SPLITS, N_REPEATS, TOP_K = 5, 10, 30


def load(path):
    df = pd.read_csv(path)
    df = df[df["outcome"].notna()]
    X = df[[c for c in df.columns if c.startswith("gene_")]].to_numpy(float)
    return X, df["outcome"].to_numpy(int), df["patient_id"].astype(str).to_numpy()


def patient_weights(groups):
    _, inv, n = np.unique(groups, return_inverse=True, return_counts=True)
    return 1.0 / n[inv]


def member_scores(Xtr, ytr, gtr, Xte):
    """Fit the members on training data; return their scores for Xte."""
    med = np.nan_to_num(np.nanmedian(Xtr, axis=0))
    Xtr, Xte = (np.where(np.isnan(A), med, A) for A in (Xtr, Xte))
    mu, sd = Xtr.mean(0), Xtr.std(0)
    keep = sd > 1e-9
    Ztr = (Xtr[:, keep] - mu[keep]) / sd[keep]
    Zte = (Xte[:, keep] - mu[keep]) / sd[keep]
    w = patient_weights(gtr)
    # 1. all genes, linear    2. all genes, RBF
    out = []
    for kernel, C in (("linear", 0.01), ("rbf", 1.0)):
        m = SVC(kernel=kernel, C=C, gamma=1.0 / Ztr.shape[1], class_weight="balanced")
        out.append(m.fit(Ztr, ytr, sample_weight=w).decision_function(Zte))
    # 3. sparse: top genes by t-test on patient means, then ridge logistic
    P = pd.DataFrame(Ztr).groupby(gtr).mean()
    yp = pd.Series(ytr).groupby(gtr).first().loc[P.index].to_numpy()
    P = P.to_numpy()
    a, b = P[yp == 1], P[yp == 0]
    t = (a.mean(0) - b.mean(0)) / np.sqrt(a.var(0) / len(a) + b.var(0) / len(b) + 1e-6)
    top = np.argsort(-np.abs(t))[:TOP_K]
    m = LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000)
    out.append(m.fit(Ztr[:, top], ytr, sample_weight=w).decision_function(Zte[:, top]))
    return out


def blend(scores):
    return np.mean([rankdata(s) for s in scores], axis=0)


def cv_auc(X, y, groups, repeats=N_REPEATS, seed=0, members=False):
    pats, first = np.unique(groups, return_index=True)
    yp = y[first]
    k = max(2, min(N_SPLITS, np.bincount(yp, minlength=2).min()))
    w = patient_weights(groups)
    res = []
    for r in range(repeats):
        for _, te in StratifiedKFold(k, shuffle=True, random_state=seed + r).split(pats, yp):
            test = np.isin(groups, pats[te])
            if len(np.unique(y[test])) < 2:
                continue
            s = member_scores(X[~test], y[~test], groups[~test], X[test])
            res.append([roc_auc_score(y[test], v, sample_weight=w[test]) for v in [blend(s)] + s])
    m = np.mean(res, axis=0)
    return m if members else float(m[0])


def main():
    warnings.filterwarnings("ignore")
    X, y, groups = load(sys.argv[1])
    auc = cv_auc(X, y, groups)
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
    print(f"patient-grouped CV AUC: {auc:.3f}")


if __name__ == "__main__":
    main()
