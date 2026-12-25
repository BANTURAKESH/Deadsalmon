"""Estimate how well the protein profile predicts the genetic condition (outcome).

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Each CSV row is one measurement; rows from the same mouse share a mouse_id and
an outcome. Rows from one mouse must never be split between training and test,
otherwise the model can recognise the mouse rather than the condition (on this
data, a random row-level split gives AUC ~0.99, which is pure leakage). So all
evaluation is grouped by mouse_id.

Model: median imputation + random forest (fixed, untuned hyperparameters).
Estimate: out-of-fold AUC pooled over all rows, averaged over 5 repeated
grouped, stratified 5-fold splits.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

warnings.filterwarnings("ignore")

N_SPLITS = 5
N_REPEATS = 5


def main(input_path, output_path):
    df = pd.read_csv(input_path)
    feature_cols = [c for c in df.columns if c.startswith("feature_")]
    X = df[feature_cols].to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=int)
    groups = df["mouse_id"].to_numpy()

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=0,
        ),
    )

    aucs = []
    for seed in range(N_REPEATS):
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        oof = np.zeros(len(y))
        for train_idx, test_idx in cv.split(X, y, groups):
            fitted = clone(model)
            fitted.fit(X[train_idx], y[train_idx])
            oof[test_idx] = fitted.predict_proba(X[test_idx])[:, 1]
        aucs.append(roc_auc_score(y, oof))

    auc = float(np.mean(aucs))
    with open(output_path, "w") as fh:
        json.dump({"auc": auc}, fh)
    return auc


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
