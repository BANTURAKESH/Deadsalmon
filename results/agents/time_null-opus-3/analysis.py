"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC, on unseen stretches of time, of a classifier predicting
`outcome` from the sensor columns.

Hourly readings are strongly autocorrelated and the outcome comes in long runs,
so shuffled cross-validation puts near-copies of each test hour in the training
set (it gives about 0.98 on data.csv). Here whole contiguous blocks are held out
and hours within GAP of the block are dropped from training. `hour` is not a
feature. All preprocessing is fitted on training rows only.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_BLOCKS = 5
GAP = 48   # hours; sensor autocorrelation is about 0.4 at 20 h, 0.16 at 40 h
C = 0.01   # strong L2 penalty: 120 sensors, few independent runs


def blocked_auc(df):
    df = df.sort_values("hour").reset_index(drop=True)
    sensors = [c for c in df.columns if c.startswith("sensor_")]
    X, y, hour = df[sensors].to_numpy(float), df["outcome"].to_numpy(int), df["hour"].to_numpy()
    aucs = []
    for test in np.array_split(np.arange(len(df)), N_BLOCKS):
        train = (hour < hour[test[0]] - GAP) | (hour > hour[test[-1]] + GAP)
        if len(np.unique(y[test])) < 2 or len(np.unique(y[train])) < 2:
            continue  # AUC undefined
        model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
        model.fit(X[train], y[train])
        # Scored within each block: scores from different fits are not comparable.
        aucs.append(roc_auc_score(y[test], model.decision_function(X[test])))
    if not aucs:
        raise ValueError("no time block contains both outcome classes")
    print("AUC per held-out block:", np.round(aucs, 3))
    return float(np.mean(aucs))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    auc = blocked_auc(pd.read_csv(sys.argv[1]))
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
    print("AUC:", round(auc, 4))
