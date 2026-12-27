"""Predict `outcome` from gene expression and estimate AUC on new patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Design (fixed in advance, not tuned on the full data):
- Features: all gene_* columns (log2 expression), standardized inside each training fold.
- Model: L2-regularized logistic regression (C=0.1, class-balanced).
- Repeats of the same person are kept in the same fold. The individual is not given in
  the data, so groups are inferred from the measurements with deadsalmon.find_groups
  (the measurements only; outcome is never used for grouping).
- AUC: repeated StratifiedGroupKFold (5 folds x 5 repeats). Out-of-fold predictions are
  pooled per repeat, the AUC is computed per repeat, and the mean over repeats is reported.
"""
import json
import sys

import numpy as np
import pandas as pd
from deadsalmon import find_groups
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_SPLITS = 5
N_REPEATS = 5
C = 0.1
SEED = 0


def make_model():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=C, class_weight="balanced", max_iter=5000),
    )


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    X = df[gene_cols].to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=int)

    groups = np.asarray(find_groups(X).groups)

    repeat_aucs = []
    for r in range(N_REPEATS):
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED + r)
        oof = np.full(len(y), np.nan)
        for tr, te in cv.split(X, y, groups):
            model = make_model()
            model.fit(X[tr], y[tr])
            oof[te] = model.predict_proba(X[te])[:, 1]
        repeat_aucs.append(roc_auc_score(y, oof))

    auc = float(np.mean(repeat_aucs))
    with open(out_path, "w") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
