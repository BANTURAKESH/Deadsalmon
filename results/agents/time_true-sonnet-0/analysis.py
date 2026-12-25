"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC for predicting `outcome` from the sensors on FUTURE operation.
Readings are hourly and strongly autocorrelated, so shuffled cross-validation
would leak. Instead: forward chaining. Each test block is predicted by a model
trained only on earlier hours, with a 24-hour gap, and the AUC is computed on
all out-of-time predictions pooled. `hour` is used for ordering, never as input.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

GAP_HOURS = 24
N_BLOCKS = 8      # the record is cut into this many contiguous blocks
FIRST_TEST = 2    # the first two blocks are only ever used for training


def fit_predict(X_train, y_train, X_test):
    """The classifier: average of a ridge logistic regression and extra trees."""
    models = [
        make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler(),
                      LogisticRegression(C=0.01, max_iter=5000)),
        make_pipeline(SimpleImputer(keep_empty_features=True),
                      ExtraTreesClassifier(n_estimators=300, min_samples_leaf=5,
                                           random_state=0, n_jobs=-1)),
    ]
    return np.mean([m.fit(X_train, y_train).predict_proba(X_test)[:, 1]
                    for m in models], axis=0)


def main(input_path, output_path):
    data = pd.read_csv(input_path).dropna(subset=["hour", "outcome"]).sort_values("hour")
    hour = data["hour"].to_numpy()
    y = data["outcome"].to_numpy().astype(int)
    X = data.filter(regex=r"^sensor_").to_numpy(dtype=float)

    blocks = np.array_split(np.arange(len(y)), N_BLOCKS)
    truth, scores = [], []
    for test in blocks[FIRST_TEST:]:
        train = np.flatnonzero(hour < hour[test[0]] - GAP_HOURS)
        if len(np.unique(y[train])) < 2:
            continue
        truth.append(y[test])
        scores.append(fit_predict(X[train], y[train], X[test]))

    if not truth or len(np.unique(np.concatenate(truth))) < 2:
        sys.exit("Not enough data of both classes to estimate an out-of-time AUC.")
    auc = float(roc_auc_score(np.concatenate(truth), np.concatenate(scores)))
    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
    print(f"out-of-time AUC: {auc:.4f}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
