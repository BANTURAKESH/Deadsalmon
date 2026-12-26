"""Predict compound type (outcome) from cell-image features.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Method
- Features: every column whose name starts with "feature_".
- Scale: each feature is rank-transformed to a normal distribution inside the
  model pipeline (fit on training folds only). This handles the features on
  a 1e15-1e18 scale and the isolated spikes in the raw data.
- Model: logistic regression (L2, C=0.01) on the transformed features.
- Leakage control: rows that look like repeats of one another (same source
  material) are grouped with deadsalmon.find_groups, which uses the features
  only (never the outcome). Cross-validation keeps each group in one fold.
  Random CV gave AUC about 0.8 here, but that is inflated by these repeats.
- Estimate: mean over 3 repeated StratifiedGroupKFold splits (5 folds each)
  of the pooled out-of-fold AUC.
- A label-permutation null is printed as a diagnostic only. It is not written
  to the output.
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
from sklearn.preprocessing import QuantileTransformer, StandardScaler

from deadsalmon import find_groups

warnings.filterwarnings("ignore")

N_REPEATS = 3
N_FOLDS = 5
N_PERM = 10
C_REG = 0.01


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        QuantileTransformer(n_quantiles=200, output_distribution="normal"),
        StandardScaler(),
        LogisticRegression(C=C_REG, max_iter=5000),
    )


def grouped_oof_auc(X, y, groups, seed):
    cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for train, test in cv.split(X, y, groups):
        model = make_model()
        model.fit(X[train], y[train])
        oof[test] = model.predict_proba(X[test])[:, 1]
    return roc_auc_score(y, oof)


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    feature_cols = [c for c in df.columns if c.startswith("feature_")]
    F = df[feature_cols].astype(float)
    X = F.values
    y = df["outcome"].astype(int).values

    # Group guess uses features only. Fill gaps with medians so it can run.
    F_filled = F.fillna(F.median())
    groups = find_groups(F_filled).groups

    aucs = [grouped_oof_auc(X, y, groups, seed) for seed in range(N_REPEATS)]
    auc = float(np.mean(aucs))
    print("grouped CV AUC per repeat:", [round(a, 3) for a in aucs])
    print("grouped CV AUC mean: %.3f" % auc)

    # Diagnostic: shuffle outcomes, keep the same groups. Should be near 0.5.
    rng = np.random.default_rng(0)
    null = []
    for i in range(N_PERM):
        y_perm = rng.permutation(y)
        null.append(grouped_oof_auc(X, y_perm, groups, seed=0))
    print("permutation null AUC: mean %.3f, 95th pct %.3f" % (np.mean(null), np.percentile(null, 95)))

    with open(out_path, "w") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
