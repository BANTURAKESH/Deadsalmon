"""Estimate how well voice-recording features predict `outcome` on new patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Design choices:
- Each patient contributes several recordings with the same outcome, so a
  row-level split leaks patient identity between train and test (naive CV gave
  AUC ~0.68 on the reference data, which is inflated). We therefore use
  StratifiedGroupKFold on `patient_id`, so every patient is either entirely in
  training or entirely in the test fold.
- Model: standardized L2 logistic regression (C=0.1). Regularization is strong
  because there are 753 features and only a few hundred patients.
- The reported AUC is the mean over 3 repeats of 5-fold grouped CV, with the
  AUC computed on the out-of-fold predictions of each repeat.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_SPLITS = 5
N_REPEATS = 3
C_REG = 0.1


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=C_REG, max_iter=2000))


def grouped_cv_auc(X, y, groups):
    aucs = []
    for seed in range(N_REPEATS):
        splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        oof = np.zeros(len(y))
        for train_idx, test_idx in splitter.split(X, y, groups):
            model = make_model()
            model.fit(X[train_idx], y[train_idx])
            oof[test_idx] = model.predict_proba(X[test_idx])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    in_path, out_path = sys.argv[1], sys.argv[2]

    df = pd.read_csv(in_path)
    feature_cols = [c for c in df.columns if c.startswith("feature_")]
    df = df.dropna(subset=["outcome", "patient_id"])
    X = df[feature_cols].to_numpy(dtype=float)
    y = df["outcome"].astype(int).to_numpy()
    groups = df["patient_id"].astype(str).to_numpy()

    # Constant / all-NaN columns carry no information; fill remaining NaNs with column medians.
    col_median = np.nanmedian(X, axis=0)
    col_median = np.where(np.isnan(col_median), 0.0, col_median)
    X = np.where(np.isnan(X), col_median, X)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        auc = grouped_cv_auc(X, y, groups)

    with open(out_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main()
