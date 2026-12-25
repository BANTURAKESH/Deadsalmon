"""Estimate how well gene expression predicts disease progression (outcome).

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Method
------
* Each patient contributes several samples with the same outcome, so the
  effective sample size is the number of patients, not rows. Random
  sample-level splits leak patient identity between train and test folds and
  inflate AUC (~0.99 on the supplied data), so all evaluation is grouped by
  patient_id.
* Classifier: standardised L2 logistic regression on all gene_* columns
  (C=0.01), fixed before scoring; no hyperparameter search on test folds.
* Estimate: out-of-fold predictions from repeated StratifiedGroupKFold
  (5 folds x 10 repeats, different patient shuffles). For each repeat the AUC
  is computed on the pooled out-of-fold predictions; the reported AUC is the
  mean over repeats.
* The final model is refit on all rows for completeness; it is not used for
  the reported AUC.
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
N_REPEATS = 10
C_REG = 0.01


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=C_REG, max_iter=5000))


def load(path):
    df = pd.read_csv(path)
    required = {"patient_id", "outcome"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    genes = [c for c in df.columns if c.startswith("gene_")]
    if not genes:
        raise ValueError("no gene_* columns found")
    if df[genes].isna().any().any():
        # Impute with per-gene median from the same file (no label information used).
        df[genes] = df[genes].fillna(df[genes].median())
    y = df["outcome"].astype(int).values
    if len(np.unique(y)) < 2:
        raise ValueError("outcome has only one class")
    return df, genes, df[genes].values.astype(float), y, df["patient_id"].values


def grouped_cv_auc(X, y, groups):
    # Patient-level class counts limit the number of folds.
    pat = pd.DataFrame({"g": groups, "y": y}).groupby("g").y.first()
    n_splits = min(N_SPLITS, int(pat.value_counts().min()))
    if n_splits < 2:
        raise ValueError("need at least 2 patients per outcome class")
    aucs = []
    for rep in range(N_REPEATS):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=rep)
        oof = np.zeros(len(y))
        for tr, te in cv.split(X, y, groups):
            model = make_model()
            model.fit(X[tr], y[tr])
            oof[te] = model.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs)), float(np.std(aucs))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    in_path, out_path = sys.argv[1], sys.argv[2]
    warnings.filterwarnings("ignore")

    df, genes, X, y, groups = load(in_path)
    auc, auc_sd = grouped_cv_auc(X, y, groups)

    # Final classifier on all data (informational; not part of the output).
    final = make_model().fit(X, y)
    print(f"rows={len(y)} patients={len(set(groups))} genes={len(genes)}")
    print(f"patient-grouped CV AUC = {auc:.3f} (sd across repeats {auc_sd:.3f})")
    print(f"training-set AUC of final model = {roc_auc_score(y, final.predict_proba(X)[:, 1]):.3f} (optimistic)")

    with open(out_path, "w") as fh:
        json.dump({"auc": auc}, fh)


if __name__ == "__main__":
    main()
