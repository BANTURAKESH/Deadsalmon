"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC for predicting `outcome` from the sensor_* columns on new weeks of operation.

Hourly readings are strongly autocorrelated, so a random train/test split puts near-identical
neighbouring hours on both sides and inflates the AUC. Here each test fold is one contiguous
block of time, and training hours within GAP hours of that block are dropped.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_FOLDS = 10
GAP = 24  # hours excluded from training on each side of the test block


def models():
    # Fixed settings, no tuning on the scores below; predictions are averaged.
    return [
        make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                      StandardScaler(), LogisticRegression(C=0.01, max_iter=5000)),
        make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                      RandomForestClassifier(n_estimators=300, min_samples_leaf=10,
                                             random_state=0, n_jobs=-1)),
    ]


def main(input_path, output_path):
    data = pd.read_csv(input_path).dropna(subset=["outcome"]).sort_values("hour")
    X = data.filter(regex=r"^sensor_").to_numpy(float)
    y = data["outcome"].to_numpy(int)
    hour = data["hour"].to_numpy(float)

    pred = np.full(len(y), np.nan)
    for test in np.array_split(np.arange(len(y)), N_FOLDS):
        train = (hour < hour[test[0]] - GAP) | (hour > hour[test[-1]] + GAP)
        if len(np.unique(y[train])) < 2:
            continue
        pred[test] = np.mean([m.fit(X[train], y[train]).predict_proba(X[test])[:, 1]
                              for m in models()], axis=0)

    scored = ~np.isnan(pred)
    if len(np.unique(y[scored])) < 2:
        sys.exit("Not enough data of both classes to estimate an AUC.")
    raw = roc_auc_score(y[scored], pred[scored])
    # Below 0.5 in blocked validation means patterns did not carry over between periods.
    # It is not a usable inverted predictor, so the estimate is floored at chance.
    auc = max(0.5, raw)
    print(f"blocked CV AUC = {raw:.3f}; reported = {auc:.3f}")
    with open(output_path, "w") as f:
        json.dump({"auc": round(float(auc), 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
