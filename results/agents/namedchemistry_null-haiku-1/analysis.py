"""Estimate how well blood-chemistry features predict `outcome` in new people.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Method
- Samples are grouped by `person_id` (several samples per person, and the outcome is
  constant within a person), so every cross-validation split keeps all samples of a
  person in the same fold. This prevents the same person from appearing in both
  training and test data.
- Feature values of 0 mean "not detected", so they are treated as missing and
  median-imputed inside each training fold.
- Model: standardised, L2-regularised logistic regression (C=0.01).
- AUC: out-of-fold AUC pooled over 5-fold StratifiedGroupKFold, averaged over
  REPEATS random splits.
- Null check: outcome is permuted across persons (with fresh splits) to see what AUC
  the pipeline reaches when there is no real relationship. The p-value is the share
  of permutations scoring at least as high as the observed AUC.
The output JSON contains only {"auc": ...}; the rest is printed to stdout.
"""
import sys
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

REPEATS = 20        # repeated grouped CV splits for the reported AUC
N_PERM = 100        # person-level label permutations for the null distribution
N_SPLITS = 5
C_REG = 0.01
SEED = 0


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=C_REG, max_iter=3000),
    )


def prepare(df):
    feats = [c for c in df.columns if c.startswith("feature_")]
    if not feats:
        raise ValueError("no feature_ columns found")
    X = df[feats].astype(float).to_numpy()
    X[X == 0] = np.nan  # 0 = not detected -> missing
    y = df["outcome"].astype(int).to_numpy()
    groups = df["person_id"].astype(str).to_numpy()
    if len(np.unique(y)) < 2:
        raise ValueError("outcome has only one class")
    # outcome must be constant within person for person-level analysis
    per_person = pd.Series(y).groupby(groups).nunique()
    if (per_person > 1).any():
        raise ValueError("outcome varies within person_id")
    return X, y, groups


def n_splits_for(y, groups):
    persons = pd.Series(y, index=groups).groupby(level=0).first()
    smallest = int(persons.value_counts().min())
    return max(2, min(N_SPLITS, smallest))


def grouped_oof_auc(X, y, groups, n_splits, seed):
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    pred = np.zeros(len(y))
    for tr, te in cv.split(X, y, groups):
        model = make_model()
        model.fit(X[tr], y[tr])
        pred[te] = model.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, pred)


def main(inp, outp):
    df = pd.read_csv(inp)
    X, y, groups = prepare(df)
    k = n_splits_for(y, groups)

    aucs = [grouped_oof_auc(X, y, groups, k, SEED + r) for r in range(REPEATS)]
    auc = float(np.mean(aucs))

    # Null: permute outcome across persons, fresh splits each time
    rng = np.random.default_rng(SEED)
    persons, inverse = np.unique(groups, return_inverse=True)
    person_y = pd.Series(y, index=groups).groupby(level=0).first().reindex(persons).to_numpy()
    null = []
    for i in range(N_PERM):
        yp = rng.permutation(person_y)[inverse]
        null.append(grouped_oof_auc(X, yp, groups, k, SEED + 1000 + i))
    null = np.asarray(null)
    p_value = float((np.sum(null >= auc) + 1) / (N_PERM + 1))

    print(f"persons={len(np.unique(groups))} samples={len(y)} features={X.shape[1]} "
          f"outcome_1={int(y.sum())} folds={k}")
    print(f"grouped-CV AUC (mean of {REPEATS} repeats): {auc:.3f} "
          f"(sd across repeats {np.std(aucs):.3f}, range {min(aucs):.3f}-{max(aucs):.3f})")
    print(f"permutation null AUC: mean {null.mean():.3f}, sd {null.std():.3f}, "
          f"95th pct {np.percentile(null, 95):.3f}, max {null.max():.3f}")
    print(f"permutation p-value: {p_value:.3f}")

    with open(outp, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
