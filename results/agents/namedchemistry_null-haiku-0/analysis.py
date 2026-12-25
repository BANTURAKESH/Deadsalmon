"""Estimate how well blood-chemistry features predict `outcome` in new people.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Method
------
* Feature values are log2 levels; 0 means "not detected", so 0 is treated as missing.
* Samples are grouped by `person_id`. People often have two samples, and the two
  samples are strongly correlated, so every evaluation splits by person: no person
  appears in both the training and the test fold.
* Classifier: median imputation + random forest (sample-level training on all rows).
* Estimate: repeated 5-fold StratifiedGroupKFold. Each person gets one score (the
  mean of their out-of-fold sample probabilities), and AUC is computed over people.
  The reported `auc` is the mean across repeats.
"""

import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

warnings.filterwarnings("ignore")

N_REPEATS = 5
N_FOLDS = 5
N_TREES = 300
SEED = 0


def load(path):
    df = pd.read_csv(path)
    feats = [c for c in df.columns if c.startswith("feature_")]
    X = df[feats].astype(float).to_numpy()
    X[X == 0] = np.nan  # 0 = not detected
    y = df["outcome"].astype(int).to_numpy()
    groups = df["person_id"].to_numpy()
    return X, y, groups


def make_model(seed):
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        RandomForestClassifier(
            n_estimators=N_TREES, min_samples_leaf=5, random_state=seed, n_jobs=-1
        ),
    )


def person_level_auc(y, p, groups):
    """Average sample probabilities per person, then AUC over people."""
    d = pd.DataFrame({"g": groups, "p": p, "y": y})
    agg = d.groupby("g").agg(p=("p", "mean"), y=("y", "first"))
    return roc_auc_score(agg["y"], agg["p"])


def cross_validated_auc(X, y, groups):
    aucs = []
    for r in range(N_REPEATS):
        cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED + r)
        oof = np.zeros(len(y))
        for tr, te in cv.split(X, y, groups):
            model = make_model(SEED + r)
            model.fit(X[tr], y[tr])
            oof[te] = model.predict_proba(X[te])[:, 1]
        aucs.append(person_level_auc(y, oof, groups))
    return float(np.mean(aucs))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    X, y, groups = load(sys.argv[1])
    auc = cross_validated_auc(X, y, groups)
    with open(sys.argv[2], "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    main()
