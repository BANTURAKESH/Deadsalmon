"""Predict `outcome` (disease progression) from gene expression.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Evaluation design
-----------------
* Each patient contributes several samples (sample_id looks like "S001-1" ...
  "S001-4") that all share one outcome. Samples from the same patient are
  therefore kept in the same CV fold (StratifiedGroupKFold on the patient ID,
  the part of sample_id before the "-"). Splitting by sample would let the
  model recognise patients it has already seen and inflate AUC to ~1.0.
* sample_id is used only for grouping, never as a feature.
* Model: standardise genes, then L2 logistic regression (C=0.01). This is a
  deliberately simple, strongly regularised linear model; it was chosen over
  feature selection, SVMs and random forests, which did no better under
  grouped CV.
* AUC = mean over repeated grouped 5-fold CV (5 repeats) of the AUC of pooled
  out-of-fold predictions.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_SPLITS = 5
N_REPEATS = 5
C_REG = 0.01


def load(path):
    df = pd.read_csv(path)
    genes = [c for c in df.columns if c.startswith("gene_")]
    if not genes:
        raise ValueError("no gene_ columns found")
    if "outcome" not in df.columns:
        raise ValueError("no outcome column found")
    y = df["outcome"].astype(int).to_numpy()
    if not set(np.unique(y)) <= {0, 1}:
        raise ValueError("outcome must be 0/1")
    X = df[genes].astype(float).to_numpy()
    if "sample_id" in df.columns:
        groups = df["sample_id"].astype(str).str.split("-").str[0].to_numpy()
    else:
        groups = np.arange(len(df)).astype(str)
    return X, y, groups


def make_model():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=C_REG, max_iter=5000),
    )


def grouped_cv_auc(X, y, groups):
    # Reduce folds if there are too few patients of one class to stratify.
    _, first_idx = np.unique(groups, return_index=True)
    n_groups = len(first_idx)
    group_y = pd.Series(y[first_idx])
    min_class = int(group_y.value_counts().min())
    n_splits = max(2, min(N_SPLITS, min_class, n_groups))

    aucs = []
    for rep in range(N_REPEATS):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=rep)
        oof = np.zeros(len(y), dtype=float)
        for tr, te in cv.split(X, y, groups):
            model = make_model()
            model.fit(X[tr], y[tr])
            oof[te] = model.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    in_path, out_path = sys.argv[1], sys.argv[2]
    X, y, groups = load(in_path)
    auc = grouped_cv_auc(X, y, groups)
    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)
        fh.write("\n")


if __name__ == "__main__":
    main()
