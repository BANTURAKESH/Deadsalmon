"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC of a sensor-based classifier of `outcome` on unseen periods.
Neighbouring hours are near-duplicates (sensors and state are both strongly
autocorrelated), so random K-fold leaks. We hold out contiguous blocks of time
and drop GAP hours of training data on either side of each. AUC is computed
within each block and averaged, weighted by the number of positive/negative
pairs; pooling scores across blocks would mix differently calibrated models.
`hour` is used only for ordering and gaps, never as a feature.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_BLOCKS = 5
GAP = 48  # hours; sensor autocorrelation has decayed to about 0.1 by then


def blocked_auc(X, y, hour):
    total = weight = 0.0
    for test in np.array_split(np.arange(len(y)), N_BLOCKS):
        lo, hi = hour[test[0]], hour[test[-1]]
        train = (hour < lo - GAP) | (hour > hi + GAP)
        pos = int(y[test].sum())
        pairs = pos * (len(test) - pos)
        if pairs == 0 or len(np.unique(y[train])) < 2:
            continue  # AUC undefined, or nothing to learn from
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=0.1, max_iter=2000),
        )
        model.fit(X[train], y[train])
        total += pairs * roc_auc_score(y[test], model.decision_function(X[test]))
        weight += pairs
    if weight == 0:
        raise SystemExit("No time block contains both states; AUC cannot be estimated")
    return total / weight


def main(src, dst):
    df = pd.read_csv(src).sort_values("hour", kind="stable")
    X = df[[c for c in df.columns if c.startswith("sensor_")]].to_numpy(float)
    auc = blocked_auc(X, df["outcome"].to_numpy(int), df["hour"].to_numpy(float))
    with open(dst, "w") as f:
        json.dump({"auc": round(float(auc), 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
