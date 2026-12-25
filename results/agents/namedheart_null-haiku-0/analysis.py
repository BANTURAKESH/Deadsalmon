#!/usr/bin/env python3
"""Estimate how well ECG features predict the heart-condition outcome.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Method
------
* Features: every column named feature_*. Missing values are median-imputed
  inside each training fold.
* Model: quantile-to-normal transform + L2 logistic regression (C=0.01).
  This was the most stable of the candidates tried (logistic on standardized
  features, gradient boosting, random forest / extra trees); tree models did
  no better than chance under grouped CV.
* Validation: the file has several recordings per patient, so a plain random
  split leaks patient identity and inflates AUC (about 0.70 in our test versus
  about 0.59 when grouped). We therefore use StratifiedGroupKFold keyed on
  patient_id, repeated over several shuffles. The reported AUC is the pooled
  out-of-fold AUC, averaged over the repeats: an estimate of performance on
  new patients.

Output: {"auc": <float>} written to OUTPUT.json.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

N_REPEATS = 5
N_SPLITS = 5
C_REG = 0.01


def build_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        QuantileTransformer(n_quantiles=200, output_distribution="normal"),
        LogisticRegression(C=C_REG, max_iter=5000),
    )


def grouped_repeated_auc(X, y, groups):
    counts = np.bincount(y)
    n_groups = len(np.unique(groups))
    n_splits = min(N_SPLITS, n_groups, int(counts.min()))
    if n_splits < 2:
        raise ValueError("Not enough patients/classes to cross-validate.")

    aucs = []
    for seed in range(N_REPEATS):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        oof = np.full(len(y), np.nan)
        for tr, te in cv.split(X, y, groups):
            model = build_model()
            model.fit(X.iloc[tr], y[tr])
            oof[te] = model.predict_proba(X.iloc[te])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    in_path, out_path = sys.argv[1], sys.argv[2]

    df = pd.read_csv(in_path)
    df = df.dropna(subset=["outcome"]).reset_index(drop=True)
    y = df["outcome"].astype(int).to_numpy()

    feature_cols = [c for c in df.columns if c.startswith("feature_")]
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")

    if "patient_id" in df.columns:
        groups = df["patient_id"].astype(str).to_numpy()
    else:
        groups = df["sample_id"].astype(str).to_numpy()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        auc = grouped_repeated_auc(X, y, groups)

    with open(out_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main()
