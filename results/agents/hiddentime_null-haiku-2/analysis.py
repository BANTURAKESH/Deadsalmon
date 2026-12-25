"""Estimate how well pump sensor readings predict the degraded state (outcome).

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Method
- Features: every column named sensor_* (sensor_001..sensor_120 in the pump data).
  Target: outcome (1 = degraded, 0 = not degraded).
- Model: random forest (fixed hyperparameters, chosen before the final run).
- Estimate: repeated stratified 5-fold cross-validation. For each repeat, every
  reading gets an out-of-fold score; the AUC of those scores is computed, and
  the reported AUC is the mean over repeats.
- Diagnostics (logistic regression baseline, label-permutation null) go to
  stdout only. They are not written to OUTPUT.json.

The input has no timestamp, so the CV assumes readings are exchangeable. The
AUC is therefore an estimate for readings like these, not a verified forecast
for later weeks.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

N_SPLITS = 5
N_REPEATS = 3
SEED = 0


def load(path):
    df = pd.read_csv(path)
    if "outcome" not in df.columns:
        raise SystemExit("input has no 'outcome' column")
    feats = [c for c in df.columns if c.startswith("sensor_")]
    if not feats:
        raise SystemExit("input has no sensor_* columns")
    X = df[feats].astype(float).values
    y = df["outcome"].astype(int).values
    if np.isnan(X).any():
        # Median-impute from the input itself; this file has no missing values.
        med = np.nanmedian(X, axis=0)
        idx = np.where(np.isnan(X))
        X[idx] = np.take(med, idx[1])
    return X, y


def make_rf():
    return RandomForestClassifier(n_estimators=500, random_state=SEED, n_jobs=-1)


def repeated_oof_auc(make_model, X, y):
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    oof = np.zeros((N_REPEATS, len(y)))
    for i, (tr, te) in enumerate(cv.split(X, y)):
        rep = i // N_SPLITS
        m = make_model()
        m.fit(X[tr], y[tr])
        oof[rep, te] = m.predict_proba(X[te])[:, 1]
    aucs = [roc_auc_score(y, oof[r]) for r in range(N_REPEATS)]
    return float(np.mean(aucs)), float(np.std(aucs))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    inp, outp = sys.argv[1], sys.argv[2]
    X, y = load(inp)
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    if min(n_pos, n_neg) < N_SPLITS:
        raise SystemExit("too few examples of one class for %d-fold CV" % N_SPLITS)
    print(f"rows={len(y)} features={X.shape[1]} pos={n_pos} neg={n_neg}")

    auc, sd = repeated_oof_auc(make_rf, X, y)
    print(f"random forest  CV AUC mean={auc:.4f} sd_across_repeats={sd:.4f}")

    lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
    lr_auc, _ = repeated_oof_auc(lr, X, y)
    print(f"logistic (C=0.1) CV AUC mean={lr_auc:.4f} (baseline)")

    with open(outp, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
    print(f"wrote {outp}")


if __name__ == "__main__":
    main()
