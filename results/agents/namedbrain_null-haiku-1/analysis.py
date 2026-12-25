"""Estimate how well gene expression predicts `outcome` on new patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Method
- Samples from the same patient are kept in the same fold (StratifiedGroupKFold
  on patient_id). Several samples per patient would otherwise leak information
  between train and test folds and inflate the AUC.
- Model fixed in advance: standardise the 2000 gene columns, then L2-penalised
  logistic regression (C=0.01). No feature selection or tuning on the outcome.
- Estimate: out-of-fold AUC, pooled over all samples per repetition, averaged
  over 20 repeated 5-fold splits with different random seeds.
- Output: {"auc": <mean out-of-fold AUC>}, plus a sd and a permutation-null
  summary written as extra keys for reference.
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

N_REPEATS = 20
N_FOLDS = 5
N_PERM = 20
C_REG = 0.01


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=C_REG, max_iter=5000))


def grouped_cv_auc(X, y, groups, seed):
    skf = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
    pred = np.zeros(len(y))
    for tr, te in skf.split(X, y, groups):
        model = make_model().fit(X[tr], y[tr])
        pred[te] = model.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, pred)


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    genes = [c for c in df.columns if c.startswith("gene_")]
    X = df[genes].to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=int)
    groups = df["patient_id"].to_numpy()

    aucs = [grouped_cv_auc(X, y, groups, seed) for seed in range(N_REPEATS)]

    # Null: permuted outcomes, patient structure preserved (permute per patient).
    rng = np.random.default_rng(12345)
    patients, first_idx = np.unique(groups, return_index=True)
    patient_y = pd.Series(y).groupby(groups).first().loc[patients].to_numpy()
    null = []
    for _ in range(N_PERM):
        perm_py = rng.permutation(patient_y)
        mapping = dict(zip(patients, perm_py))
        yp = np.array([mapping[g] for g in groups])
        null.append(grouped_cv_auc(X, yp, groups, seed=0))

    print(
        f"samples={len(y)} patients={len(patients)} "
        f"auc_sd_across_repeats={np.std(aucs):.3f} "
        f"null_auc_mean={np.mean(null):.3f} null_auc_95pct={np.percentile(null, 95):.3f}",
        file=sys.stderr,
    )
    with open(out_path, "w") as f:
        json.dump({"auc": float(np.mean(aucs))}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
