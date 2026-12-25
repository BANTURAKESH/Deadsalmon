"""Predict the pump's degraded state (`outcome`) from sensor columns.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Method
------
* Model: median imputation -> standardisation -> L2 logistic regression
  (C=0.1) on all sensor columns. Chosen up front; no model search on the
  reported number and no feature selection (which would have to be redone
  inside every fold to avoid optimistic bias).
* Estimate of AUC on new operation: the model is scored with
  leave-group-out CV, where the groups are clusters of the sensor vectors
  (KMeans, labels only used for grouping, never outcome). This is a proxy
  for "new operating periods" because the file has no timestamp. The
  ordinary repeated stratified 5-fold CV is also computed and printed for
  comparison.
* Controls printed for sanity: a permuted-label run (should be ~0.5).

Writes {"auc": <mean grouped-CV AUC>} to OUTPUT.json.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
SEED = 0
N_CLUSTERS = 4


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=5000),
    )


def load(path):
    df = pd.read_csv(path)
    if "outcome" not in df.columns:
        raise SystemExit("input has no 'outcome' column")
    df = df.dropna(subset=["outcome"])
    y = df["outcome"].astype(int).to_numpy()
    if set(np.unique(y)) - {0, 1}:
        raise SystemExit("outcome must be 0/1")
    X = df.drop(columns="outcome").apply(pd.to_numeric, errors="coerce")
    X = X.to_numpy(dtype=float)
    return X, y


def grouped_auc(X, y, groups):
    aucs = []
    for tr, te in GroupKFold(n_splits=len(np.unique(groups))).split(X, y, groups):
        if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
            continue  # AUC undefined for a single-class fold
        m = make_model().fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
    return float(np.mean(aucs)), aucs


def repeated_cv_auc(X, y):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    aucs = []
    for tr, te in cv.split(X, y):
        m = make_model().fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
    return float(np.mean(aucs)), float(np.std(aucs))


def main(in_path, out_path):
    X, y = load(in_path)
    print(f"rows={len(y)} sensors={X.shape[1]} positives={int(y.sum())}")

    Xs = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(X))
    groups = KMeans(n_clusters=N_CLUSTERS, n_init=10, random_state=SEED).fit_predict(Xs)

    g_mean, g_folds = grouped_auc(X, y, groups)
    print("grouped-CV folds:", [round(a, 3) for a in g_folds])
    print(f"grouped-CV AUC (reported): {g_mean:.4f}")

    r_mean, r_sd = repeated_cv_auc(X, y)
    print(f"repeated stratified 5x5 CV AUC: {r_mean:.4f} +- {r_sd:.4f}")

    rng = np.random.default_rng(SEED)
    perm_mean, _ = repeated_cv_auc(X, rng.permutation(y))
    print(f"permuted-label control AUC: {perm_mean:.4f}")

    with open(out_path, "w") as f:
        json.dump({"auc": round(g_mean, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
