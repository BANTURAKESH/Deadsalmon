"""Predict `outcome` from protein levels and estimate the AUC on NEW mice.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Each mouse contributes several rows that look alike and share one outcome, so
every cross-validation split keeps all rows of a mouse on the same side.
Splitting by row lets the model recognise the mouse and inflates the AUC.

The model is fixed (no tuning on the CV score, which would bias it upward).
The AUC is per measurement (row), averaged over repeated grouped 5-fold CV.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

N_REPEATS = 10


def main(input_path, output_path):
    data = pd.read_csv(input_path).dropna(subset=["outcome", "mouse_id"])
    X = data.filter(regex=r"^feature_").to_numpy(dtype=float)
    y = data["outcome"].to_numpy(dtype=int)
    mice = data["mouse_id"].to_numpy()

    mice_per_class = data.groupby("outcome")["mouse_id"].nunique()
    if len(mice_per_class) < 2 or mice_per_class.min() < 2:
        sys.exit("Need both outcomes, each with at least 2 mice.")
    n_splits = int(min(5, mice_per_class.min()))

    model = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        ExtraTreesClassifier(n_estimators=200, random_state=0, n_jobs=-1),
    )

    aucs = []
    for seed in range(N_REPEATS):
        cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
        pred = np.full(len(y), np.nan)
        for train, test in cv.split(X, y, mice):
            model.fit(X[train], y[train])
            pred[test] = model.predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y, pred))

    auc = float(np.mean(aucs))
    with open(output_path, "w") as f:
        json.dump({"auc": auc}, f)
    print(f"AUC on unseen mice: {auc:.3f} (range over repeats {min(aucs):.3f}-{max(aucs):.3f})")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
