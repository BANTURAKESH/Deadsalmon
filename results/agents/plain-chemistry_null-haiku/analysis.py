"""Estimate how well blood-feature levels predict `outcome` on new people.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Method
- Features: every column named feature_* (log2 levels). A value of 0 means
  "not detected"; it is treated as missing and imputed with the column minimum
  minus 1 (a left-censoring style fill), so the detection pattern stays visible.
- Model: rank average of (a) L2-regularised logistic regression on standardised
  features and (b) an ExtraTrees forest. Both are fit inside each CV fold, so no
  preprocessing or model step sees the held-out people.
- Estimate: repeated stratified 5-fold CV; the reported AUC is the mean of the
  per-fold test AUCs over all repeats (an estimate of performance on new people).
- Output: {"auc": <float>} to OUTPUT.json.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_SPLITS = 5
N_REPEATS = 5
SEED = 1


def load(path):
    df = pd.read_csv(path)
    feats = [c for c in df.columns if c.startswith("feature_")]
    X = np.array(df[feats].apply(pd.to_numeric, errors="coerce"), dtype=float)
    X[~np.isfinite(X)] = 0.0
    y = df["outcome"].to_numpy(dtype=int)
    return X, y


def impute(Xtr, Xte):
    X_tr = np.where(Xtr == 0, np.nan, Xtr)
    X_te = np.where(Xte == 0, np.nan, Xte)
    with np.errstate(all="ignore"):
        col_min = np.nanmin(X_tr, axis=0)
    fill = np.where(np.isnan(col_min), 0.0, col_min - 1.0)
    A = np.where(np.isnan(X_tr), fill, X_tr)
    B = np.where(np.isnan(X_te), fill, X_te)
    return A, B


def fold_auc(Xtr, ytr, Xte, yte):
    A, B = impute(Xtr, Xte)
    logit = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=5000))
    logit.fit(A, ytr)
    p_logit = logit.predict_proba(B)[:, 1]
    forest = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=2,
                                  n_jobs=-1, random_state=SEED)
    forest.fit(A, ytr)
    p_forest = forest.predict_proba(B)[:, 1]
    blended = rankdata(p_logit) + rankdata(p_forest)
    return roc_auc_score(yte, blended)


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    X, y = load(sys.argv[1])
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    aucs = [fold_auc(X[tr], y[tr], X[te], y[te]) for tr, te in cv.split(X, y)]
    result = {"auc": float(round(np.mean(aucs), 4))}
    with open(sys.argv[2], "w") as fh:
        json.dump(result, fh)


if __name__ == "__main__":
    main()
