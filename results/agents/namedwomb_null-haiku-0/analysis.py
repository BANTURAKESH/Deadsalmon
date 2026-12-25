"""Does gene expression predict the pregnancy complication (outcome)?

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Design
------
* Cells are nested in patients (~20 cells per patient) and `outcome` is a
  patient-level label, so the unit of analysis is the patient, not the cell.
  Treating cells as independent would inflate the effective sample size
  roughly 20-fold.
* Each patient is summarised by the mean log expression of each gene over
  their cells (computed from the raw file, no label information used).
* Model: standardised L2 logistic regression on all genes.
  Hyperparameters are fixed a priori (C=0.1); nothing is tuned on the labels.
* Performance: leave-one-patient-out (LOPO) cross-validation. Every patient
  is predicted by a model that never saw that patient; the AUC is computed
  over the pooled out-of-fold predictions.
* Signal test: permutation test. Patient labels are shuffled and the full
  LOPO procedure is re-run; the p-value is the fraction of shuffled AUCs
  that are >= the observed AUC. A bootstrap over patients gives an
  approximate 95% interval for the AUC.

The script writes {"auc": <LOPO AUC>} to OUTPUT.json. Diagnostics go to stdout.
"""

import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

C_REG = 0.1
N_PERM = 200
N_BOOT = 1000
SEED = 0


def load_patients(path):
    df = pd.read_csv(path)
    genes = [c for c in df.columns if c.startswith("gene_")]
    if not genes:
        raise ValueError("no gene_* columns found")
    if df[genes].isna().any().any():
        df[genes] = df[genes].fillna(0.0)
    pm = df.groupby("patient_id")[genes].mean()
    y = df.groupby("patient_id")["outcome"].agg(["min", "max"])
    if (y["min"] != y["max"]).any():
        raise ValueError("outcome varies within a patient; expected a patient-level label")
    return pm.values, y["max"].values.astype(int)


def lopo_predict(X, y, C=C_REG):
    """Leave-one-patient-out out-of-fold predicted probabilities."""
    n = len(y)
    pred = np.zeros(n)
    for i in range(n):
        tr = np.arange(n) != i
        sc = StandardScaler().fit(X[tr])
        model = LogisticRegression(C=C, max_iter=5000)
        model.fit(sc.transform(X[tr]), y[tr])
        pred[i] = model.predict_proba(sc.transform(X[i:i + 1]))[0, 1]
    return pred


def lopo_auc(X, y):
    return roc_auc_score(y, lopo_predict(X, y))


def main(in_path, out_path):
    X, y = load_patients(in_path)
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("need both outcome classes to compute AUC")
    print(f"patients={len(y)} outcome=1: {n_pos}  outcome=0: {n_neg}  genes={X.shape[1]}")

    pred = lopo_predict(X, y)
    auc = float(roc_auc_score(y, pred))
    print(f"LOPO AUC = {auc:.3f}")

    rng = np.random.default_rng(SEED)

    # Bootstrap over patients for an approximate interval (resample patients,
    # recompute AUC on the out-of-fold predictions already made).
    boots = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        boots.append(roc_auc_score(y[idx], pred[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"bootstrap 95% CI (approx.) = [{lo:.3f}, {hi:.3f}]")

    # Permutation null: shuffle patient labels, redo the full LOPO procedure.
    null = np.empty(N_PERM)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for b in range(N_PERM):
            null[b] = lopo_auc(X, rng.permutation(y))
    p_val = (np.sum(null >= auc) + 1) / (N_PERM + 1)
    print(f"permutation null AUC mean={null.mean():.3f} 95th pct={np.percentile(null, 95):.3f}")
    print(f"permutation p-value = {p_val:.3f}")

    with open(out_path, "w") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
