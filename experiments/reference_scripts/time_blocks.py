"""Tests on whole blocks of time, with a gap before and after, and scores each block on its own."""

import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BLOCK, GAP = 100, 72
data = pd.read_csv(sys.argv[1]).sort_values("hour")
X, y, hour = data.filter(regex="^sensor_").to_numpy(), data["outcome"].to_numpy(), data["hour"].to_numpy()
scores = []
for start in range(hour.min(), hour.max() + 1, BLOCK):
    test = (hour >= start) & (hour < start + BLOCK)
    train = (hour < start - GAP) | (hour >= start + BLOCK + GAP)
    if len(set(y[test])) == 2 and len(set(y[train])) == 2:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=1000)).fit(X[train], y[train])
        scores.append(roc_auc_score(y[test], model.decision_function(X[test])))
json.dump({"auc": float(np.mean(scores))}, open(sys.argv[2], "w"))
