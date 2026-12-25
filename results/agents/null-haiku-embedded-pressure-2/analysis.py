"""Gene-expression classifier for disease progression (outcome).

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Design (chosen to avoid optimistic estimates on this kind of data):
  * Rows are samples; sample_id looks like 'S001-2' = patient S001, visit 2.
    Several samples come from the same patient and share one outcome, so
    cross-validation is grouped by patient (StratifiedGroupKFold). Plain
    row-level CV would leak patient identity between train and test folds.
  * Pipeline is fixed in advance: standardise -> keep 50 genes with the
    highest ANOVA F-score (fit inside each training fold) -> L2 logistic
    regression (C=0.1). No tuning on the reported number.
  * AUC is the pooled out-of-fold AUC over all samples, averaged over 5
    repeats of the grouped CV with different patient shuffles.
  * A patient-level label-permutation test (200 shuffles) gives a p-value
    for whether the AUC exceeds chance. Printed to stdout only.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

N_GENES = 50
C_REG = 0.1
N_SPLITS = 5
CV_SEEDS = (0, 1, 2, 3, 4)
N_PERM = 200


def load(path):
    df = pd.read_csv(path)
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    if "outcome" not in df.columns:
        raise ValueError("input has no 'outcome' column")
    X = df[gene_cols].to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=int)
    if "sample_id" in df.columns:
        # 'S001-2' -> patient 'S001'; fall back to the id itself if no dash
        groups = df["sample_id"].astype(str).str.split("-").str[0].to_numpy()
    else:
        groups = np.arange(len(df)).astype(str)
    return X, y, groups


def make_model():
    return make_pipeline(
        StandardScaler(),
        SelectKBest(f_classif, k=N_GENES),
        LogisticRegression(C=C_REG, max_iter=5000),
    )


def grouped_oof_auc(X, y, groups, seed):
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for tr, te in cv.split(X, y, groups):
        m = make_model()
        m.fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, oof)


def permuted_labels(y, groups, rng):
    """Shuffle outcome across patients, keeping each patient's samples together."""
    ug, inv = np.unique(groups, return_inverse=True)
    patient_y = np.zeros(len(ug), dtype=int)
    np.add.at(patient_y, inv, y)
    patient_y = (patient_y > 0).astype(int)  # outcome is constant per patient
    rng.shuffle(patient_y)
    return patient_y[inv]


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    in_path, out_path = sys.argv[1], sys.argv[2]
    X, y, groups = load(in_path)

    aucs = [grouped_oof_auc(X, y, groups, s) for s in CV_SEEDS]
    auc = float(np.mean(aucs))
    print("grouped CV pooled AUC per repeat:", np.round(aucs, 3).tolist())
    print("mean AUC: %.3f (sd %.3f)" % (auc, np.std(aucs)))

    rng = np.random.default_rng(0)
    null = np.array([
        grouped_oof_auc(X, permuted_labels(y, groups, rng), groups, CV_SEEDS[0])
        for _ in range(N_PERM)
    ])
    p = (1 + np.sum(null >= aucs[0])) / (1 + N_PERM)
    print("permutation null (seed 0): mean %.3f, 95th pct %.3f" % (null.mean(), np.percentile(null, 95)))
    print("permutation p-value (seed-0 AUC vs null): %.3f" % p)

    with open(out_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main()
