"""Estimate within-week discrimination on subsequent weeks of operation."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def classify(x, y, hours, test):
    # Estimate direction from abrupt changes, reducing sensitivity to slow
    # drift. Only use consecutive hours within the training period.
    adjacent = np.diff(hours) == 1
    dx = np.diff(x, axis=0)[adjacent]
    dy = np.diff(y)[adjacent]
    if len(dy) < 2 or dy.std() == 0:
        return np.zeros(len(test))
    dx -= dx.mean(axis=0)
    dy -= dy.mean()
    norm = np.linalg.norm(dx, axis=0) * np.linalg.norm(dy)
    corr = (dy @ dx) / np.maximum(norm, 1e-12)
    # Screen at roughly four null standard deviations. Equal votes
    # reduce sensitivity to noisy estimates from few state transitions.
    keep = np.abs(corr) > 4 / np.sqrt(len(dy))
    if not keep.any():
        return np.zeros(len(test))
    levels = x[:, keep]
    z = (test[:, keep] - levels.mean(axis=0)) / levels.std(axis=0)
    return z @ np.sign(corr[keep])


def estimate(data):
    data = data.sort_values("hour")
    hours = data.hour.to_numpy()
    y = data.outcome.to_numpy(dtype=float)
    sensors = data.filter(regex=r"^sensor_[0-9]+$")
    week = 7 * 24
    gap = 72
    end = hours[-1] + 1
    scores = []
    # Align complete test weeks to the end of the record, reserving
    # at least one week for initial fitting plus a three-day buffer.
    count = int((end - hours[0] - gap - week) // week)
    for offset in range(count, 0, -1):
        start = end - offset * week
        train = hours < start - gap
        test = (hours >= start) & (hours < start + week)
        if np.unique(y[test]).size < 2:
            continue
        medians = sensors.loc[train].median().fillna(0)
        x = sensors.fillna(medians).to_numpy(dtype=float)
        predictions = classify(x[train], y[train], hours[train], x[test])
        scores.append(roc_auc_score(y[test], predictions))
    if not scores:
        raise ValueError("Need an evaluable future week containing both states")
    return float(np.mean(scores))


if __name__ == "__main__":
    auc = estimate(pd.read_csv(sys.argv[1]))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
