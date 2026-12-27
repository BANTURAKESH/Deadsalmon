"""Estimate how well blood gene expression predicts `outcome`.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Model: standardise the gene columns, then L2-penalised logistic regression.
The penalty strength C is chosen by an inner 5-fold CV inside each outer fold,
so the reported AUC is an honest out-of-sample estimate, not a tuned maximum.

Estimate: repeated stratified 5-fold outer CV (3 repeats). For each repeat the
out-of-fold predictions for all samples are pooled and scored with ROC AUC;
the reported `auc` is the mean over repeats.

Writes {"auc": <number>} to OUTPUT.json.
"""
import json
import sys
import warnings

warnings.filterwarnings("ignore")  # sklearn deprecation notices only; not data issues

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_OUTER_SPLITS = 5
N_REPEATS = 3
C_GRID = [0.1, 0.3, 1, 3, 10]
SEED = 0


def load(path):
    df = pd.read_csv(path)
    if "outcome" not in df.columns:
        raise ValueError("input has no 'outcome' column")
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    if not gene_cols:
        raise ValueError("input has no 'gene_*' columns")
    X = df[gene_cols].to_numpy(dtype=float)
    y = df["outcome"].to_numpy().astype(int)
    if len(np.unique(y)) != 2:
        raise ValueError("outcome must contain both classes 0 and 1")
    return X, y


def make_model():
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegressionCV(
            Cs=C_GRID,
            cv=inner_cv,
            scoring="roc_auc",
            max_iter=5000,
            random_state=SEED,
        ),
    )


def cross_validated_auc(X, y):
    outer = RepeatedStratifiedKFold(
        n_splits=N_OUTER_SPLITS, n_repeats=N_REPEATS, random_state=SEED
    )
    per_repeat = []
    oof_by_repeat = [np.zeros(len(y)) for _ in range(N_REPEATS)]
    for i, (train, test) in enumerate(outer.split(X, y)):
        repeat = i // N_OUTER_SPLITS
        model = make_model().fit(X[train], y[train])
        oof_by_repeat[repeat][test] = model.predict_proba(X[test])[:, 1]
    for oof in oof_by_repeat:
        per_repeat.append(roc_auc_score(y, oof))
    return float(np.mean(per_repeat))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    in_path, out_path = sys.argv[1], sys.argv[2]
    X, y = load(in_path)
    auc = cross_validated_auc(X, y)
    with open(out_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main()
