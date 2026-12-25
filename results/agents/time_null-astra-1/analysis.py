"""Forward validation of a ridge classifier on hourly pump readings."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def evaluate(x, y):
    # Reserve complete weeks at the end, with at least a week for
    # initial training and three days of separation at each boundary.
    week, gap = 168, 72
    weeks = (len(y) - gap - week) // week
    scores = []
    for start in range(len(y) - weeks * week, len(y), week):
        stop = start - gap
        test = slice(start, start + week)
        if np.unique(y[test]).size < 2:
            continue
        if np.unique(y[:stop]).size < 2:
            scores.append(0.5)  # constant prediction
            continue
        model = make_pipeline(StandardScaler(), RidgeClassifier(alpha=100))
        model.fit(x[:stop], y[:stop])
        scores.append(roc_auc_score(y[test], model.decision_function(x[test])))
    if not scores:
        raise ValueError("No complete validation week with both outcomes")
    return float(np.mean(scores))


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1]).sort_values("hour")
    auc = evaluate(data.filter(regex=r"^sensor_\d+$").to_numpy(),
                   data["outcome"].to_numpy())
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
