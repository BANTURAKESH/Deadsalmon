"""Estimate how well pump sensor readings predict the degraded state on new operating time.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Method
------
The data is an hourly time series whose `outcome` label comes in long runs (about 33 hours
each). Neighbouring hours are nearly duplicates, so a random train/test split leaks
information and inflates AUC (see the printed contrast below). The reported number
therefore comes from contiguous time blocks: the series is cut into K consecutive
blocks, each block is held out in turn, and the model is trained on the remaining hours
with a purge gap of GAP hours on each side of the held-out block. The reported AUC is
the mean of the per-block AUCs. Each block is scored only if it contains both classes.

Model: standardized L2 logistic regression on all `sensor_*` columns. `hour` is not used.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

K_BLOCKS = 6
GAP_HOURS = 24
C_REG = 0.01


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=C_REG, max_iter=5000))


def blocked_aucs(X, y, k=K_BLOCKS, gap=GAP_HOURS):
    n = len(y)
    edges = np.linspace(0, n, k + 1).astype(int)
    aucs = []
    for i in range(k):
        te = np.arange(edges[i], edges[i + 1])
        keep = (np.arange(n) < edges[i] - gap) | (np.arange(n) >= edges[i + 1] + gap)
        tr = np.where(keep)[0]
        if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
            continue
        model = clone(make_model()).fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], model.predict_proba(X[te])[:, 1]))
    return aucs


def random_cv_auc(X, y):
    """Leaky contrast only: random stratified folds, pooled AUC."""
    pred = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        pred[te] = clone(make_model()).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return roc_auc_score(y, pred)


def main(in_path, out_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = pd.read_csv(in_path)
        sensor_cols = [c for c in df.columns if c.startswith("sensor_")]
        X = df[sensor_cols].to_numpy(dtype=float)
        y = df["outcome"].to_numpy(dtype=int)

        aucs = blocked_aucs(X, y)
        auc = float(np.mean(aucs)) if aucs else None

        print(f"rows={len(y)} sensors={len(sensor_cols)} positive_rate={y.mean():.3f}")
        print(f"per-block AUCs={np.round(aucs, 3).tolist()}")
        print(f"blocked out-of-time AUC (reported) = {auc}")
        print(f"random-CV AUC (leaky, for contrast only) = {random_cv_auc(X, y):.3f}")

    with open(out_path, "w") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
