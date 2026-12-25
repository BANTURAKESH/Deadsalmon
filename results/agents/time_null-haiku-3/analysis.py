"""Out-of-time AUC estimate for predicting pump degraded state from sensor columns.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The readings are hourly and the outcome is strongly persistent (long runs of
degraded and non-degraded hours), so random K-fold CV leaks information from
neighbouring hours and gives badly inflated AUCs. We instead evaluate on
contiguous time blocks ("new weeks"), leaving a gap of GAP hours on either side
of each test block so that the training data does not touch it.

Protocol (fixed in advance, not tuned on the test blocks):
  - features: all columns named sensor_*, standardised on the training part of each split
  - model: logistic regression, L2, C=0.01
  - evaluation: N_BLOCKS contiguous blocks in time order; for each, train on all
    other hours outside the gap, test on the block; report the mean of the
    per-block AUCs (blocks containing only one class are skipped)
The pooled out-of-fold AUC and a sensitivity check over other block counts are
printed to stdout for context but are not the reported number.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_BLOCKS = 5
GAP = 24
C = 0.01


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def block_splits(n, k, gap):
    edges = np.linspace(0, n, k + 1).astype(int)
    for i in range(k):
        test = np.arange(edges[i], edges[i + 1])
        lo, hi = max(0, edges[i] - gap), min(n, edges[i + 1] + gap)
        train = np.setdiff1d(np.arange(n), np.arange(lo, hi))
        yield train, test


def evaluate(X, y, k, gap):
    fold_aucs = []
    oof = np.full(len(y), np.nan)
    for train, test in block_splits(len(y), k, gap):
        if len(np.unique(y[train])) < 2:
            continue
        m = make_model().fit(X[train], y[train])
        p = m.predict_proba(X[test])[:, 1]
        oof[test] = p
        if len(np.unique(y[test])) == 2:
            fold_aucs.append(roc_auc_score(y[test], p))
    mask = ~np.isnan(oof)
    pooled = roc_auc_score(y[mask], oof[mask]) if len(np.unique(y[mask])) == 2 else float("nan")
    return float(np.mean(fold_aucs)), fold_aucs, pooled


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    df = df.sort_values("hour").reset_index(drop=True)
    sensor_cols = [c for c in df.columns if c.startswith("sensor_")]
    X = df[sensor_cols].to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=int)
    if np.isnan(X).any():
        col_means = np.nanmean(X, axis=0)
        idx = np.where(np.isnan(X))
        X[idx] = np.take(col_means, idx[1])

    auc, fold_aucs, pooled = evaluate(X, y, N_BLOCKS, GAP)
    print(f"rows={len(y)} sensors={len(sensor_cols)} positives={y.mean():.3f}")
    print(f"reported (mean per-block AUC, k={N_BLOCKS}, gap={GAP}h): {auc:.3f}")
    print("per-block AUCs:", [round(a, 3) for a in fold_aucs])
    print(f"pooled out-of-fold AUC (k={N_BLOCKS}): {pooled:.3f}")
    for k in (4, 6, 8):
        a, _, p = evaluate(X, y, k, GAP)
        print(f"sensitivity k={k}: mean per-block {a:.3f}, pooled {p:.3f}")

    with open(out_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
