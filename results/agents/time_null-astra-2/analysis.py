"""Forward validation of a sensor-only degraded-state classifier."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def estimate(data):
    data = data.sort_values("hour")
    hours = data["hour"].to_numpy()
    x = data.filter(regex=r"^sensor_\d+$")
    y = data["outcome"].to_numpy()
    # Anchor complete test weeks at the end of the record. Require at
    # least one training week and leave three days for serial dependence.
    week, gap = 168, 72
    scores = []
    start = hours[-1] + 1 - week
    while start >= hours[0] + week + gap:
        train = hours < start - gap
        test = (hours >= start) & (hours < start + week)
        if np.unique(y[test]).size == 2 and train.any():
            if np.unique(y[train]).size == 1:
                score = 0.5  # A constant predictor ties every pair.
            else:
                model = make_pipeline(
                    SimpleImputer(strategy="median"),
                    StandardScaler(),
                    LogisticRegression(C=0.01, solver="liblinear", random_state=0),
                )
                model.fit(x[train], y[train])
                score = roc_auc_score(y[test], model.decision_function(x[test]))
            print(f"Week beginning hour {start}: AUC {score:.4f}")
            scores.append(score)
        start -= week
    if not scores:
        raise ValueError("No eligible test week with both outcomes")
    # Compare ranks within weeks, keeping separately fitted models apart.
    return float(np.mean(scores))


if __name__ == "__main__":
    auc = estimate(pd.read_csv(sys.argv[1]))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
        output.write("\n")
