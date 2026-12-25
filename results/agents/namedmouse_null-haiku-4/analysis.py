"""Estimate how well the protein profile predicts the genetic condition (outcome)
on new mice.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Method
- Rows are measurements; several rows share a mouse_id and always share the
  outcome. The unit of prediction is therefore the mouse, and all
  cross-validation folds are grouped by mouse_id so no mouse is in both
  training and test data.
- Model: median imputation of missing protein values, standardisation,
  L2 logistic regression (C=0.1).
- Evaluation: repeated stratified group 5-fold CV. Each mouse gets one score
  (mean of its out-of-fold row probabilities). AUC is computed on those
  per-mouse scores, and the result is averaged over repeats.
- Writes {"auc": <number>} to OUTPUT.json.
"""
import json
import sys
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

N_REPEATS = 10
N_SPLITS = 5
C_REG = 0.1


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=C_REG, max_iter=2000),
    )


def mouse_level_auc(oof, y, groups):
    """AUC over mice, using each mouse's mean out-of-fold score."""
    scores = pd.Series(oof).groupby(groups).mean()
    labels = pd.Series(y).groupby(groups).first().loc[scores.index]
    if labels.nunique() < 2:
        return float("nan")
    return roc_auc_score(labels.values, scores.values)


def grouped_cv_auc(X, y, groups):
    aucs = []
    n_splits = min(N_SPLITS, int(pd.Series(y).groupby(groups).first().value_counts().min()))
    for rep in range(N_REPEATS):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=rep)
        oof = np.zeros(len(y))
        for tr, te in cv.split(X, y, groups):
            model = make_model()
            model.fit(X[tr], y[tr])
            oof[te] = model.predict_proba(X[te])[:, 1]
        aucs.append(mouse_level_auc(oof, y, groups))
    return float(np.nanmean(aucs))


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    feature_cols = [c for c in df.columns if c.startswith("feature_")]
    X = df[feature_cols].astype(float).values
    y = df["outcome"].astype(int).values
    groups = df["mouse_id"].values

    auc = grouped_cv_auc(X, y, groups)
    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
