"""Estimate how well acoustic voice features predict `outcome` on new patients.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Method
- Features: every column named feature_*. Missing or infinite values are
  imputed with the training-fold median (none are present in the current data).
- Model: ExtraTreesClassifier (500 trees, min_samples_leaf=2, balanced class
  weights). Chosen over logistic regression and LightGBM/RandomForest in a
  grouped-CV comparison; all were near chance except the tree ensembles.
- Validation: StratifiedGroupKFold by patient_id, so every recording of a
  patient is held out together. Recordings from one patient share an outcome,
  so a random split would leak patient identity and inflate AUC.
  5 folds, repeated with 3 shuffles; the AUC is pooled out-of-fold predictions
  per repeat, averaged over repeats.
- Output: {"auc": <mean out-of-fold AUC>}.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

N_SPLITS = 5
N_REPEATS = 3
SEED = 0


def load(path):
    df = pd.read_csv(path)
    feature_cols = [c for c in df.columns if c.startswith("feature_")]
    if not feature_cols:
        raise ValueError("no feature_* columns found")
    X = np.array(df[feature_cols].apply(pd.to_numeric, errors="coerce"), dtype=float, copy=True)
    X[~np.isfinite(X)] = np.nan
    y = df["outcome"].to_numpy().astype(int)
    groups = df["patient_id"].to_numpy()
    return X, y, groups


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        ExtraTreesClassifier(
            n_estimators=500,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=SEED,
        ),
    )


def grouped_cv_auc(X, y, groups):
    aucs = []
    n_patients = len(np.unique(groups))
    n_splits = min(N_SPLITS, n_patients)
    for rep in range(N_REPEATS):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED + rep)
        oof = np.full(len(y), np.nan)
        for train, test in cv.split(X, y, groups):
            model = make_model()
            model.fit(X[train], y[train])
            oof[test] = model.predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    X, y, groups = load(sys.argv[1])
    auc = grouped_cv_auc(X, y, groups)
    with open(sys.argv[2], "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    main()
