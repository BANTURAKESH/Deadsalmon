"""Predict `outcome` (disease progression) from gene expression.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Evaluation design
-----------------
* Each patient contributes several samples and every sample of a patient has the
  same outcome. Random K-fold would put samples of the same patient in both the
  training and test folds, which inflates AUC badly (about 0.99 on this data for
  an unrelated reason). We therefore use StratifiedGroupKFold keyed on
  `patient_id`, so a patient is only ever in one fold.
* The model is fixed in advance: standardise all genes, then L2-regularised
  logistic regression (C=0.01). It is not chosen by comparing candidates on the
  test folds.
* The reported AUC is the pooled out-of-fold AUC, averaged over 10 random
  repeats of the grouped 5-fold split. The standard deviation over repeats is
  written too.

Output: {"auc": <mean out-of-fold AUC>, ...}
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

warnings.filterwarnings("ignore")

N_REPEATS = 10
N_SPLITS = 5
C_REG = 0.01


def make_model():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=C_REG, max_iter=5000),
    )


def grouped_oof_auc(X, y, groups, seed):
    """Pooled out-of-fold AUC for one grouped stratified split."""
    oof = np.zeros(len(y))
    splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    for tr, te in splitter.split(X, y, groups):
        model = make_model()
        model.fit(X[tr], y[tr])
        oof[te] = model.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, oof)


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    X = df[gene_cols].to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=int)
    groups = df["patient_id"].to_numpy()

    aucs = [grouped_oof_auc(X, y, groups, seed) for seed in range(N_REPEATS)]
    result = {
        "auc": float(np.mean(aucs)),
        "auc_sd_over_repeats": float(np.std(aucs)),
        "n_samples": int(len(y)),
        "n_patients": int(len(np.unique(groups))),
        "n_genes": int(len(gene_cols)),
        "cv": f"StratifiedGroupKFold(n_splits={N_SPLITS}, groups=patient_id), {N_REPEATS} repeats",
        "model": f"StandardScaler + LogisticRegression(C={C_REG}, L2)",
    }
    with open(out_path, "w") as fh:
        json.dump(result, fh, indent=2)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
