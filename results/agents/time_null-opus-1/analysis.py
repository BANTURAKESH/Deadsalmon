"""Estimate how well the sensors predict `outcome` in unseen periods of operation.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Hourly readings and the outcome are both strongly autocorrelated, so randomly
shuffled cross-validation puts near-copies of each test hour in the training set
and gives a badly inflated AUC. Here each test fold is one contiguous block of
time, and hours within GAP_HOURS of it are dropped from training.

The AUC is the mean of the within-fold AUCs. Predictions are not pooled across
folds, because each fold's model has a different baseline score.
A circular-shift null (outcome rotated in time against the sensors, which keeps
the autocorrelation of both) is printed for context. It does not alter the AUC.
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

N_FOLDS = 5
GAP_HOURS = 48
N_SHIFTS = 50


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.01, max_iter=2000),
    )


def blocked_aucs(X, y, hour):
    """AUC in each contiguous test block that contains both classes."""
    aucs = []
    for test in np.array_split(np.arange(len(y)), N_FOLDS):
        train = (hour < hour[test[0]] - GAP_HOURS) | (hour > hour[test[-1]] + GAP_HOURS)
        if len(np.unique(y[test])) < 2 or len(np.unique(y[train])) < 2:
            continue
        model = make_model().fit(X[train], y[train])
        aucs.append(roc_auc_score(y[test], model.decision_function(X[test])))
    return aucs


def main(input_path, output_path):
    df = pd.read_csv(input_path).sort_values("hour", kind="stable")
    y = df["outcome"].to_numpy().astype(int)
    hour = df["hour"].to_numpy()
    X = df[[c for c in df.columns if c.startswith("sensor_")]].to_numpy(float)

    folds = blocked_aucs(X, y, hour)
    if not folds:
        sys.exit("No time block has both outcome classes; AUC cannot be estimated.")
    auc = float(np.mean(folds))
    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)

    print(f"rows={len(y)} state runs={1 + np.count_nonzero(np.diff(y))}")
    print("fold AUCs:", np.round(folds, 3), "mean:", round(auc, 4))

    n = len(y)
    shifts = np.unique(np.linspace(0.05 * n, 0.95 * n, N_SHIFTS).astype(int))
    null = [blocked_aucs(X, np.roll(y, s), hour) for s in shifts]
    null = np.array([np.mean(a) for a in null if a])
    if len(null):
        p = (1 + np.sum(null >= auc)) / (1 + len(null))
        lo, hi = np.percentile(null, [5, 95])
        print(f"circular-shift null: mean={null.mean():.3f} "
              f"5-95%=[{lo:.3f}, {hi:.3f}] one-sided p={p:.3f}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
