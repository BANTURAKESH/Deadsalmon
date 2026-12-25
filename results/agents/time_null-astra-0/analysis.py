"""Estimate mean weekly ROC AUC using expanding chronological training sets."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def weekly_scores(data):
    data = data.sort_values("hour")
    hours = data.hour.to_numpy()
    x = data.filter(regex=r"^sensor_\d+$")
    y = data.outcome.to_numpy()
    # Anchor full test weeks at the last reading. Leave at least one
    # week for training and three days for sensor persistence to decay.
    week = 168
    gap = 72
    scores = []
    end = hours.max() + 1
    while end - week - gap - hours.min() >= week:
        start = end - week
        train = hours < start - gap
        test = (hours >= start) & (hours < end)
        end = start
        if np.unique(y[test]).size < 2:
            continue  # No positive-negative pairs for AUC.
        if np.unique(y[train]).size < 2:
            scores.append(0.5)  # A constant classifier ties every pair.
            continue
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=0.01, solver="liblinear", random_state=0),
        )
        model.fit(x[train], y[train])
        scores.append(roc_auc_score(y[test], model.decision_function(x[test])))
    if not scores:
        raise ValueError("No eligible test week with both outcomes")
    return scores[::-1]


if __name__ == "__main__":
    source, destination = sys.argv[1:]
    auc = float(np.mean(weekly_scores(pd.read_csv(source))))
    with open(destination, "w", encoding="utf-8") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
        output.write("\n")
