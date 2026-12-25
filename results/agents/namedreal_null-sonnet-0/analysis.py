"""Estimate the AUC for predicting `outcome` on NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

* All recordings of a patient stay in the same fold (no patient is in both train and test).
* The model is fixed in advance (no tuning or feature selection against the test folds);
  all preprocessing is fitted on the training folds only.
* The AUC is per recording, out of fold, averaged over repeated 5-fold splits.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

SEED, FOLDS, MAX_REPEATS, TIME_BUDGET = 0, 5, 10, 35.0


def load(path):
    d = pd.read_csv(path)
    features = [c for c in d.columns if c not in ("sample_id", "patient_id", "outcome")]
    X = d[features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    return X.to_numpy(float), d["outcome"].to_numpy(int), pd.factorize(d["patient_id"].astype(str))[0]


def out_of_fold(X, y, groups, seed):
    pred = np.zeros(len(y))
    cv = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed)
    for train, test in cv.split(X, y, groups):
        linear = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            QuantileTransformer(n_quantiles=min(200, len(train)), output_distribution="normal",
                                random_state=SEED),
            LogisticRegression(C=0.003, max_iter=5000),
        )
        trees = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            ExtraTreesClassifier(n_estimators=200, max_features="sqrt", min_samples_leaf=3,
                                 random_state=SEED, n_jobs=-1),
        )
        for model in (linear, trees):
            model.fit(X[train], y[train])
            pred[test] += 0.5 * model.predict_proba(X[test])[:, 1]
    return pred


def main(input_path, output_path):
    start = time.time()
    X, y, groups = load(input_path)
    aucs = []
    for repeat in range(MAX_REPEATS):
        aucs.append(roc_auc_score(y, out_of_fold(X, y, groups, SEED + repeat)))
        elapsed = time.time() - start
        if elapsed * (repeat + 2) / (repeat + 1) > TIME_BUDGET:
            break
    auc = float(np.mean(aucs))
    with open(output_path, "w") as f:
        json.dump({"auc": auc}, f)
    print(f"AUC {auc:.4f} (split-to-split sd {np.std(aucs):.4f}, {len(aucs)} repeats, "
          f"{time.time() - start:.1f}s)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
