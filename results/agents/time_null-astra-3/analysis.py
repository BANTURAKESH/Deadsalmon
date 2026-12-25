"""Estimate future-week discrimination with expanding training windows."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


def evaluate(data):
    data = data.sort_values("hour")
    hours = data.hour.to_numpy() - data.hour.min()
    x = data.filter(regex=r"^sensor_\d+$").to_numpy()
    y = data.outcome.to_numpy()
    scores, weights = [], []
    for start in range(168, int(hours.max()) + 1, 168):
        # Separate persistent sensor trajectories across the boundary.
        train = hours < start - 48
        test = (hours >= start) & (hours < start + 168)
        if np.unique(y[test]).size < 2 or not train.any():
            continue
        auc = 0.5  # A single training class gives constant predictions.
        if np.unique(y[train]).size == 2:
            scaler = StandardScaler()
            features = scaler.fit_transform(x[train])
            model = RidgeClassifier(alpha=float(train.sum()))
            model.fit(features, y[train])
            predictions = model.decision_function(scaler.transform(x[test]))
            auc = roc_auc_score(y[test], predictions)
        scores.append(auc)
        weights.append(int(test.sum()))
    if not scores:
        raise ValueError("No later week contains both outcome classes")
    # Compare scores only within the same fitted model.
    return float(np.average(scores, weights=weights)), scores


if __name__ == "__main__":
    auc, _ = evaluate(pd.read_csv(sys.argv[1]))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output)
