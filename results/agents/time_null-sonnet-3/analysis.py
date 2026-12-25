"""Predict pump degraded state from sensors; estimate AUC on unseen stretches of time.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Why not random cross-validation: sensors drift slowly and the state persists for many
hours, so a random split lets a model recognise the time period from neighbouring hours
and copy its label. Here every test block is contiguous, a gap of hours around it is
dropped from training, and the feature transform is chosen inside the training data only.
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

OUTER_BLOCKS, INNER_BLOCKS, GAP_HOURS = 8, 6, 24
# None = raw readings; a number = reading minus its mean over the trailing N hours
# (uses current and past sensor values only, never the outcome).
WINDOWS = [None, 24, 48, 96]


def features(df, window):
    X = df.filter(like="sensor_")
    if window is None:
        return X.to_numpy(float)
    timed = X.set_axis(pd.to_datetime(df["hour"], unit="h"), axis=0)
    base = timed.rolling(f"{window}h", min_periods=1).mean()
    return X.to_numpy(float) - base.to_numpy(float)


def blocked_auc(Z, y, hour, rows, n_blocks):
    """Mean within-block AUC (weighted by positive-negative pairs) over the given rows.

    Scores from different fold models are not pooled: their base rates differ.
    """
    aucs, weights = [], []
    for test in np.array_split(rows, n_blocks):
        train = rows[(hour[rows] < hour[test[0]] - GAP_HOURS) |
                     (hour[rows] > hour[test[-1]] + GAP_HOURS)]
        pairs = y[test].sum() * (len(test) - y[test].sum())
        if pairs == 0 or len(np.unique(y[train])) < 2:
            continue
        aucs.append(roc_auc_score(y[test], fit(Z[train], y[train]).predict_proba(Z[test])[:, 1]))
        weights.append(pairs)
    return float(np.average(aucs, weights=weights)) if aucs else np.nan


def fit(Z, y):
    model = make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler(),
                          LogisticRegression(C=0.01, max_iter=5000))
    return model.fit(Z, y)


def main(input_path, output_path):
    df = pd.read_csv(input_path).sort_values("hour").reset_index(drop=True)
    y = df["outcome"].to_numpy(int)
    hour = df["hour"].to_numpy(float)
    Zs = {w: features(df, w) for w in WINDOWS}
    rows = np.arange(len(df))

    aucs, weights = [], []
    for test in np.array_split(rows, OUTER_BLOCKS):
        train = rows[(hour < hour[test[0]] - GAP_HOURS) | (hour > hour[test[-1]] + GAP_HOURS)]
        pairs = y[test].sum() * (len(test) - y[test].sum())
        if pairs == 0 or len(np.unique(y[train])) < 2:
            continue  # AUC is undefined for a block with a single state
        inner = {w: blocked_auc(Z, y, hour, train, INNER_BLOCKS) for w, Z in Zs.items()}
        best = max(inner, key=lambda w: np.nan_to_num(inner[w], nan=-1))
        score = fit(Zs[best][train], y[train]).predict_proba(Zs[best][test])[:, 1]
        aucs.append(roc_auc_score(y[test], score))
        weights.append(pairs)
        print(f"hours {hour[test[0]]:.0f}-{hour[test[-1]]:.0f}: window={best} AUC={aucs[-1]:.3f}")

    if not aucs:
        sys.exit("No test block contains both states; AUC cannot be estimated.")
    auc = float(np.average(aucs, weights=weights))
    print(f"estimated AUC on unseen time blocks: {auc:.3f}")
    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
