"""Estimate mean within-week ROC AUC using expanding training windows."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def evaluate(data):
    data = data.sort_values("hour")
    hours = data.hour.to_numpy()
    x = data.filter(regex=r"^sensor_[0-9]+$").to_numpy()
    y = data.outcome.to_numpy()
    week, gap = 168, 72
    scores = []
    # Anchor complete test weeks at the end and reserve a week for training.
    for start in range(int(hours[-1]) + 1 - week, int(hours[0]) + week + gap - 1, -week):
        train = hours < start - gap
        test = (hours >= start) & (hours < start + week)
        if not train.any() or np.unique(y[test]).size < 2:
            continue  # AUC needs both states in the test week.
        if np.unique(y[train]).size == 1:
            scores.append(0.5)  # Constant classifier.
            continue
        # Strong regularization for many sensors and few independent episodes.
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              RidgeClassifier(alpha=x.shape[1]))
        model.fit(x[train], y[train])
        scores.append(roc_auc_score(y[test], model.decision_function(x[test])))
    if not scores:
        raise ValueError("No evaluable week with both states and enough history")
    return scores


if __name__ == "__main__":
    scores = evaluate(pd.read_csv(sys.argv[1]))
    print("Weekly AUCs (latest first)", scores)
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": float(np.mean(scores))}, output)
        output.write("\n")
