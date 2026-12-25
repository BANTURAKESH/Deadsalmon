"""Does the sensor data predict the degraded state of the pump?

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Method
------
* Input: hourly readings with columns `hour`, `outcome` (0/1) and `sensor_*`.
* Model: standardised, L2-regularised logistic regression on all sensor columns
  (median imputation of any missing values, fitted inside each training fold).
* Honest estimate: blocked (contiguous-time) 5-fold cross-validation. Readings
  are hourly and the outcome comes in long runs, so random K-fold would leak
  neighbouring hours into training and overstate performance. Each test block
  is a stretch of consecutive hours; training excludes a 24-hour buffer on
  both sides of it. The reported AUC is the mean of the per-block AUCs, which
  mimics scoring new stretches of operation with a model trained on the rest.
* Output: {"auc": <mean blocked-CV AUC>} written to OUTPUT.json.
  Diagnostics (pooled AUC, per-block AUCs, a label-shift null and a final
  model fitted on all rows) are printed to stdout only.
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
GAP_HOURS = 24
C_REG = 0.1
N_NULL = 200  # circular-shift replicates for the null diagnostic


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=C_REG, max_iter=5000),
    )


def blocked_cv(X, y, hours, shift=0):
    """Mean per-block AUC and pooled out-of-fold AUC under blocked CV."""
    n = len(y)
    folds = np.array_split(np.arange(n), N_FOLDS)
    idx = np.arange(n)
    aucs, oof = [], np.full(n, np.nan)
    for te in folds:
        lo, hi = te[0], te[-1]
        tr = idx[(idx < lo - GAP_HOURS) | (idx > hi + GAP_HOURS)]
        model = make_model().fit(X[tr], y[tr])
        p = model.predict_proba(X[te])[:, 1]
        oof[te] = p
        if len(np.unique(y[te])) == 2:
            aucs.append(roc_auc_score(y[te], p))
    return float(np.mean(aucs)), aucs, float(roc_auc_score(y, oof))


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    df = df.sort_values("hour").reset_index(drop=True)
    sensor_cols = [c for c in df.columns if c.startswith("sensor_")]
    if not sensor_cols:
        raise SystemExit("no sensor_* columns found")
    X = df[sensor_cols].to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=int)
    hours = df["hour"].to_numpy()

    auc, block_aucs, pooled = blocked_cv(X, y, hours)
    print(f"rows={len(y)} sensors={len(sensor_cols)} positives={y.mean():.3f}")
    print("per-block AUC:", np.round(block_aucs, 3).tolist())
    print(f"mean blocked-CV AUC={auc:.3f}  pooled out-of-fold AUC={pooled:.3f}")

    # Null: circularly shift the labels against the sensors. This keeps the
    # long runs of the outcome but breaks any real sensor-outcome link.
    rng = np.random.default_rng(0)
    nulls = []
    for _ in range(N_NULL):
        shift = int(rng.integers(len(y) // 10, len(y) - len(y) // 10))
        nulls.append(blocked_cv(X, np.roll(y, shift), hours)[0])
    nulls = np.array(nulls)
    print(
        "shift-null AUC: median=%.3f 95%%=%.3f 99%%=%.3f  p=%.3f"
        % (np.median(nulls), np.quantile(nulls, 0.95), np.quantile(nulls, 0.99),
           (np.sum(nulls >= auc) + 1) / (N_NULL + 1))
    )

    final = make_model().fit(X, y)
    print("in-sample AUC of final model (optimistic):",
          round(float(roc_auc_score(y, final.predict_proba(X)[:, 1])), 3))

    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
