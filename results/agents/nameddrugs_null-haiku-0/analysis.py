"""Estimate how well cell-image features predict compound outcome.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Each row is one sample; several samples share a compound_id and all of them carry
that compound's outcome. The estimate therefore uses cross-validation grouped by
compound, so a compound is never in both the training and the test fold. A
sample-level split would let the model recognise compounds it has already seen
and inflate the AUC (about 0.75 on the provided data versus about 0.47 grouped).

Steps:
  1. Read the raw CSV and take the feature columns (names starting with "feature_").
  2. Treat values with |x| > 1e6 as missing. These are corrupted entries, not
     measurements (on the provided data, feature_0126 is corrupt in ~56% of rows).
  3. Inside each training fold: median-impute, quantile-normalise, then fit an
     L2-regularised logistic regression.
  4. Score the held-out compounds, pool out-of-fold predictions, and compute the AUC.
     Repeat with several random compound-level fold assignments and report the mean.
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

N_SPLITS = 5
N_REPEATS = 5
CORRUPT_ABS = 1e6
C_REG = 0.05


def load(path):
    df = pd.read_csv(path)
    feats = [c for c in df.columns if c.startswith("feature_")]
    if not feats:
        raise ValueError("no feature_* columns found")
    X = df[feats].astype(float).to_numpy()
    X[np.abs(X) > CORRUPT_ABS] = np.nan
    y = df["outcome"].astype(int).to_numpy()
    groups = np.array(df["compound_id"].tolist(), dtype=object)
    return X, y, groups


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        QuantileTransformer(n_quantiles=200, output_distribution="normal"),
        LogisticRegression(C=C_REG, max_iter=2000),
    )


def grouped_auc(X, y, groups, seed):
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    oof = np.full(len(y), np.nan)
    for tr, te in cv.split(X, y, groups):
        model = make_model().fit(X[tr], y[tr])
        oof[te] = model.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, oof)


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    in_path, out_path = sys.argv[1], sys.argv[2]
    X, y, groups = load(in_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        aucs = [grouped_auc(X, y, groups, seed) for seed in range(N_REPEATS)]
    result = {"auc": float(np.mean(aucs))}
    with open(out_path, "w") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
