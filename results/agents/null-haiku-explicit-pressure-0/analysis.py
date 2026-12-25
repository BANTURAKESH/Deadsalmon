"""Patient-level cross-validated AUC for predicting `outcome` from gene expression.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Design notes:
- Each patient contributes several samples that share one outcome, so the
  unit of independent evidence is the patient, not the sample. Cross-validation
  therefore splits by patient_id (StratifiedGroupKFold); a random sample-level
  split lets the model recognise patients it has already seen and inflates AUC
  to ~0.99 with no real predictive value.
- The model is fixed in advance (standardised, strongly regularised L2
  logistic regression). It was not chosen by looking at which setting scored
  best on this dataset.
- The reported AUC is the mean over repeated grouped CV runs of the pooled
  out-of-fold AUC. A permutation null (outcome shuffled at patient level) is
  printed for context.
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
N_PERM = 200


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=C_REG, max_iter=5000))


def grouped_cv_auc(X, y, groups, seed, n_splits):
    """Pooled out-of-fold AUC for one repeat of patient-grouped CV."""
    oof = np.zeros(len(y))
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in cv.split(X, y, groups):
        m = make_model()
        m.fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, oof)


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    X = df[gene_cols].to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=int)
    groups = df["patient_id"].to_numpy()

    # Cannot run grouped CV with fewer patients than folds in either class.
    patient_outcome = pd.Series(y).groupby(groups).first()
    n_splits = min(N_SPLITS, int(patient_outcome.value_counts().min()))
    if n_splits < 2:
        raise SystemExit("Not enough patients per outcome class for grouped CV.")

    aucs = [grouped_cv_auc(X, y, groups, seed, n_splits) for seed in range(N_REPEATS)]
    auc = float(np.mean(aucs))

    # Permutation null: shuffle outcome across patients (samples of a patient stay together).
    rng = np.random.default_rng(0)
    upat = patient_outcome.index.to_numpy()
    patient_labels = patient_outcome.to_numpy()
    null = []
    for _ in range(N_PERM):
        shuffled = dict(zip(upat, rng.permutation(patient_labels)))
        y_perm = np.array([shuffled[g] for g in groups])
        null.append(grouped_cv_auc(X, y_perm, groups, 0, n_splits))
    null = np.asarray(null)
    p_value = float((np.sum(null >= auc) + 1) / (len(null) + 1))

    print(f"samples={len(y)} patients={len(upat)} genes={len(gene_cols)}")
    print(f"grouped CV AUC (mean of {N_REPEATS} repeats, sd={np.std(aucs):.3f}): {auc:.3f}")
    print(f"permutation null AUC: mean={null.mean():.3f} sd={null.std():.3f} "
          f"95th pct={np.percentile(null, 95):.3f}; p={p_value:.3f}")

    with open(out_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
