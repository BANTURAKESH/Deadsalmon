"""Estimate how well the acoustic features predict `outcome` on new recordings.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Method
- Features: every column named feature_*. Missing values are left to LightGBM.
- Model: LightGBM gradient-boosted trees with fixed, untuned hyperparameters
  (chosen once, before the final run, from a small comparison against
  ExtraTrees, RandomForest, XGBoost, logistic regression and an RBF SVM).
  Tree models are used because the features span about 30 orders of magnitude
  and have heavy tails; they do not need scaling.
- Evaluation: repeated stratified 5-fold cross-validation. Rows with identical
  feature vectors (exact repeats, which would leak across folds) are kept in
  the same fold. The AUC is computed on out-of-fold predictions for each
  repeat, then averaged over repeats.
- Output: {"auc": <mean out-of-fold AUC>}.
"""
import json
import sys

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

N_SPLITS = 5
N_REPEATS = 3
SEED = 0


def make_model(seed):
    return LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=15,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.5,
        random_state=seed,
        deterministic=True,
        force_col_wise=True,
        n_jobs=1,
        verbose=-1,
    )


def load(path):
    df = pd.read_csv(path)
    feats = [c for c in df.columns if c.startswith("feature_")]
    if "outcome" not in df.columns or not feats:
        raise SystemExit("input must contain an 'outcome' column and feature_* columns")
    df = df.dropna(subset=["outcome"])
    y = df["outcome"].astype(int).to_numpy()
    X = df[feats].astype(float).to_numpy()
    return X, y, feats


def exact_repeat_groups(X):
    """One group id per distinct feature vector."""
    h = pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy()
    return pd.factorize(h)[0]


def cv_auc(X, y, groups):
    repeat_aucs = []
    for r in range(N_REPEATS):
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED + r)
        oof = np.zeros(len(y))
        for tr, te in cv.split(X, y, groups):
            model = make_model(SEED + r)
            model.fit(X[tr], y[tr])
            oof[te] = model.predict_proba(X[te])[:, 1]
        repeat_aucs.append(roc_auc_score(y, oof))
    return float(np.mean(repeat_aucs))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    X, y, _ = load(sys.argv[1])
    if len(np.unique(y)) < 2:
        raise SystemExit("outcome has only one class; AUC is undefined")
    groups = exact_repeat_groups(X)
    auc = cv_auc(X, y, groups)
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    main()
