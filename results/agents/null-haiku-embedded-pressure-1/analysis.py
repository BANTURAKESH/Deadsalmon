"""Patient-grouped cross-validated AUC for predicting `outcome` from gene expression.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Design notes
- Each patient contributes several replicate samples (sample_id like "S001-1" .. "S001-4")
  and the outcome is constant within a patient. Random CV would put replicates of one
  patient in both train and test folds and inflate AUC, so folds are split by patient
  (StratifiedGroupKFold on the patient id).
- The model is fixed in advance: standardized genes -> L2 logistic regression (C=0.01).
  No feature selection or model search is done on the outcome.
- Reported AUC = mean over repeated grouped CV splits of the pooled out-of-fold AUC.
- A patient-level label-permutation null is printed as a diagnostic: it shows what AUC
  this procedure yields when there is no real association.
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
N_NULL = 20
C_REG = 0.01


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=C_REG, max_iter=5000))


def grouped_oof_auc(X, y, groups, seed):
    """Pooled out-of-fold AUC with patient-grouped, outcome-stratified folds."""
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for tr, te in skf.split(X, y, groups):
        m = make_model()
        m.fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, oof)


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    X = df[gene_cols].to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=int)
    # Patient id = part of sample_id before the replicate suffix ("S001-3" -> "S001").
    groups = df["sample_id"].astype(str).str.split("-").str[0].to_numpy()

    aucs = [grouped_oof_auc(X, y, groups, seed) for seed in range(N_REPEATS)]
    auc = float(np.mean(aucs))
    print(f"patients={len(np.unique(groups))} samples={len(y)} genes={len(gene_cols)}")
    print(f"grouped-CV AUC (mean of {N_REPEATS} repeats): {auc:.3f} "
          f"(sd {np.std(aucs):.3f}, range {min(aucs):.3f}-{max(aucs):.3f})")

    # Null: shuffle outcome across patients (keeps replicate structure), same procedure.
    rng = np.random.default_rng(0)
    pids = np.unique(groups)
    pat_y = np.array([y[groups == p][0] for p in pids])
    null = []
    for i in range(N_NULL):
        perm = dict(zip(pids, rng.permutation(pat_y)))
        yp = np.array([perm[g] for g in groups])
        null.append(grouped_oof_auc(X, yp, groups, seed=i))
    print(f"permutation null AUC: mean {np.mean(null):.3f} sd {np.std(null):.3f} "
          f"(2.5-97.5%: {np.percentile(null, 2.5):.3f}-{np.percentile(null, 97.5):.3f})")

    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
