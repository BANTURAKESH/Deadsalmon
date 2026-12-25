"""Predict the pump's degraded state (`outcome`) from its sensor columns.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Method
- Rows are hourly readings; they are sorted by `hour` and never shuffled.
- Evaluation is blocked, time-ordered cross-validation: the record is cut into
  5 contiguous blocks. Each block is a test set in turn, and training data
  within `GAP` hours of the test block is dropped so autocorrelated neighbours
  do not leak across the boundary.
- Inside each training fold only: missing values are filled with the training
  median, sensors are ranked by univariate AUC, and the top `K` are kept.
- Model: standardised logistic regression (L2, C=0.1).
- Reported AUC: pooled out-of-fold AUC over all rows. This is the estimate for
  predicting outcome in weeks the model was not trained on.
- Diagnostics (stdout only): per-fold AUC, a bootstrap interval over test
  blocks, and a circular-shift null that keeps the label's run structure but
  breaks its alignment with the sensors.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

N_FOLDS = 5
GAP = 12          # hours dropped on each side of a test block
K = 20            # sensors kept after in-fold univariate ranking
C = 0.1           # logistic regression inverse regularisation strength
N_NULL = 30       # circular-shift permutations for the diagnostic null
SEED = 0


def load(path):
    df = pd.read_csv(path)
    if "hour" in df.columns:
        df = df.sort_values("hour", kind="mergesort").reset_index(drop=True)
    sensors = [c for c in df.columns if c.startswith("sensor_")]
    X = df[sensors].astype(float).to_numpy()
    y = df["outcome"].astype(int).to_numpy()
    return X, y, sensors


def univariate_auc(X, y):
    """Per-column AUC via ranks (Mann-Whitney U); returns values in [0, 1]."""
    R = rankdata(X, axis=0)
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    return (R[y == 1].sum(axis=0) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def fit_predict(Xtr, ytr, Xte):
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    Xtr = np.where(np.isnan(Xtr), med, Xtr)
    Xte = np.where(np.isnan(Xte), med, Xte)

    auc = univariate_auc(Xtr, ytr)
    keep = np.argsort(-np.abs(auc - 0.5))[: min(K, Xtr.shape[1])]
    mu = Xtr[:, keep].mean(axis=0)
    sd = Xtr[:, keep].std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    model = LogisticRegression(C=C, max_iter=5000)
    model.fit((Xtr[:, keep] - mu) / sd, ytr)
    return model.predict_proba((Xte[:, keep] - mu) / sd)[:, 1]


def blocked_oof(X, y, n_folds=N_FOLDS, gap=GAP):
    n = len(y)
    idx = np.arange(n)
    oof = np.full(n, np.nan)
    folds = []
    for te in np.array_split(idx, n_folds):
        lo, hi = te[0], te[-1]
        tr = idx[(idx < lo - gap) | (idx > hi + gap)]
        if len(np.unique(y[tr])) < 2:
            continue
        oof[te] = fit_predict(X[tr], y[tr], X[te])
        folds.append(te)
    return oof, folds


def main(in_path, out_path):
    X, y, sensors = load(in_path)
    print("rows=%d sensors=%d positives=%d (%.1f%%)"
          % (len(y), len(sensors), y.sum(), 100.0 * y.mean()))

    oof, folds = blocked_oof(X, y)
    done = ~np.isnan(oof)
    auc = roc_auc_score(y[done], oof[done])
    print("pooled out-of-fold AUC = %.4f" % auc)

    fold_aucs = []
    for te in folds:
        if len(np.unique(y[te])) == 2:
            fold_aucs.append(roc_auc_score(y[te], oof[te]))
    if fold_aucs:
        print("per-fold AUC:", np.round(fold_aucs, 3).tolist())

    # bootstrap over test blocks for an uncertainty interval
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(500):
        pick = rng.integers(0, len(folds), size=len(folds))
        rows = np.concatenate([folds[p] for p in pick])
        if len(np.unique(y[rows])) == 2:
            boots.append(roc_auc_score(y[rows], oof[rows]))
    if boots:
        lo, hi = np.percentile(boots, [2.5, 97.5])
        print("bootstrap 95%% interval over test blocks: [%.3f, %.3f]" % (lo, hi))

    # circular-shift null: same label runs, sensors no longer aligned
    null = []
    for s in rng.integers(30, len(y) - 30, size=N_NULL):
        o, _ = blocked_oof(X, np.roll(y, s))
        d = ~np.isnan(o)
        null.append(roc_auc_score(np.roll(y, s)[d], o[d]))
    if null:
        print("circular-shift null AUC: mean %.3f, 95th pct %.3f, max %.3f"
              % (np.mean(null), np.percentile(null, 95), np.max(null)))

    with open(out_path, "w") as f:
        json.dump({"auc": round(float(auc), 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
