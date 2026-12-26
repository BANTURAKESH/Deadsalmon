"""Estimate how well blood-chemistry features predict `outcome` in new people.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Method
- Rows are blood samples, and several rows can come from the same person. Random
  row-level CV would put one person's samples in both train and test folds and
  inflate the AUC. So rows are first grouped into likely individuals
  (deadsalmon.find_groups, which uses the measurements only, never the outcome), and
  every CV split keeps each group entirely in one fold.
- Model: standardize -> keep the 50 features with the highest ANOVA F-score on the
  training fold only -> L2 logistic regression. Feature selection happens inside each
  training fold, so the test fold never influences which features are chosen.
- AUC is the pooled out-of-fold AUC, averaged over 10 random group-fold splits.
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

from deadsalmon import find_groups

N_FEATURES = 50
C_REG = 0.1
N_FOLDS = 5
N_REPEATS = 10


def make_model():
    return make_pipeline(
        StandardScaler(),
        SelectKBest(f_classif, k=N_FEATURES),
        LogisticRegression(C=C_REG, max_iter=5000),
    )


def group_cv_auc(X, y, groups):
    aucs = []
    for seed in range(N_REPEATS):
        splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        oof = np.zeros(len(y))
        for train, test in splitter.split(X, y, groups):
            model = make_model()
            model.fit(X[train], y[train])
            oof[test] = model.predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs))


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    feature_cols = [c for c in df.columns if c.startswith("feature_")]
    X = df[feature_cols].to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=int)

    # 0 means "not detected"; it stays as a value (lowest level) so the model can use it.
    groups = np.asarray(find_groups(X).groups)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        auc = group_cv_auc(X, y, groups)

    print(f"rows={len(y)} features={X.shape[1]} individuals={len(np.unique(groups))} "
          f"group_cv_auc={auc:.4f}")
    with open(out_path, "w") as fh:
        json.dump({"auc": auc}, fh)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
