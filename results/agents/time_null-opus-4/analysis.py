"""Predict `outcome` from the sensors and estimate AUC on unseen periods.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Hourly rows are strongly autocorrelated and the state persists for a day or
more, so shuffled CV leaks neighbouring hours and is badly optimistic. Here each
of 5 contiguous time blocks is predicted by a ridge classifier trained on the
other blocks, leaving out 48 h either side of the test block. The reported
AUC is over the pooled out-of-block scores.

A p-value is printed too: the pipeline is re-run on labels whose state runs
have been shuffled in time, which preserves how persistent the state is.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

N_BLOCKS, GAP_HOURS, RIDGE, N_NULL = 5, 48, 100.0, 1000


def auc(Y, P):
    """Column-wise AUC, ties handled by mid-ranks."""
    R = rankdata(P, axis=0)
    pos = Y.sum(0)
    neg = len(Y) - pos
    return ((R * Y).sum(0) - pos * (pos + 1) / 2) / (pos * neg)


def blocked_scores(X, Y, hour):
    """Out-of-block ridge scores for every label column of Y."""
    P = np.zeros(Y.shape)
    for test in np.array_split(np.arange(len(X)), N_BLOCKS):
        lo, hi = hour[test[0]], hour[test[-1]]
        train = (hour < lo - GAP_HOURS) | (hour > hi + GAP_HOURS)
        # all preprocessing is fitted on training rows only
        med = np.nan_to_num(np.nanmedian(X[train], axis=0))
        A = np.where(np.isnan(X[train]), med, X[train])
        B = np.where(np.isnan(X[test]), med, X[test])
        mu, sd = A.mean(0), A.std(0)
        sd[sd == 0] = 1.0
        A, B = (A - mu) / sd, (B - mu) / sd
        W = np.linalg.solve(A.T @ A + RIDGE * np.eye(A.shape[1]),
                            A.T @ (Y[train] - Y[train].mean(0)))
        P[test] = B @ W
    return P


def shuffled_runs(y, rng):
    """Shuffle run durations within each state, keeping the alternation."""
    cuts = np.r_[0, np.flatnonzero(np.diff(y)) + 1, len(y)]
    length, state = np.diff(cuts), y[cuts[:-1]]
    new = length.copy()
    for s in (0, 1):
        new[state == s] = rng.permutation(length[state == s])
    # with equal numbers of runs, either state may come first
    if (state == 0).sum() == (state == 1).sum() and rng.integers(2):
        new, state = new[::-1], state[::-1]
    return np.repeat(state, new)


def main(src, dst):
    df = pd.read_csv(src).dropna(subset=["hour", "outcome"]).sort_values("hour", kind="stable")
    y = df["outcome"].to_numpy().astype(int)
    hour = df["hour"].to_numpy(float)
    X = df[[c for c in df.columns if c.startswith("sensor_")]].to_numpy(float)

    rng = np.random.default_rng(0)
    Y = np.column_stack([y] + [shuffled_runs(y, rng) for _ in range(N_NULL)])
    a = auc(Y, blocked_scores(X, Y, hour))
    obs, null = float(a[0]), a[1:]

    with open(dst, "w") as f:
        json.dump({"auc": round(obs, 4)}, f)
    lo, hi = np.percentile(null, [2.5, 97.5])
    print(f"blocked AUC {obs:.3f}; no-signal 95% range {lo:.2f}-{hi:.2f}; "
          f"one-sided p = {(1 + (null >= obs).sum()) / (1 + N_NULL):.3f}; "
          f"{1 + np.count_nonzero(np.diff(y))} state runs")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
