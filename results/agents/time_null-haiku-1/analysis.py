"""Forward-in-time evaluation of how well pump sensor readings predict the degraded state.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Method
------
* Rows are ordered by `hour` (or file order if there is no hour column).
* Sensor readings are the `sensor_*` columns; `outcome` is the 0/1 target.
* The data are one pump's time series. Sensors drift over time and the
  outcome comes in long runs, so a random train/test split is badly
  optimistic: sensor-space nearest neighbours are almost always the
  adjacent hour, so the model just reads off the local regime. That gives
  an inflated AUC and is not what "new weeks of operation" means.
* Instead we use forward-chaining: train on everything before a cut-off,
  skip a short gap, and test on the following block. Several cut-offs are
  used and the reported AUC is the mean of the per-block AUCs.
* Model: standardised L2 logistic regression (C=0.01), median-imputed.
  It is fixed in advance, not tuned on the test blocks.

Output: {"auc": <mean forward-chaining AUC>} written to OUTPUT.json.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

CUTOFF_FRACS = (1 / 3, 1 / 2, 2 / 3, 5 / 6)
C_REG = 0.01


def load(path):
    df = pd.read_csv(path)
    if "hour" in df.columns:
        df = df.sort_values("hour", kind="mergesort").reset_index(drop=True)
    y = df["outcome"].astype(int).to_numpy()
    cols = [c for c in df.columns if c.startswith("sensor_")]
    if not cols:
        cols = [c for c in df.columns if c not in ("hour", "outcome")]
    X = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    return X, y


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=C_REG, max_iter=5000),
    )


def forward_chaining_auc(X, y):
    n = len(y)
    test_len = max(1, n // 6)
    gap = max(1, n // 60)
    aucs = []
    for frac in CUTOFF_FRACS:
        s = int(n * frac)
        tr = np.arange(0, s)
        te = np.arange(min(n, s + gap), min(n, s + gap + test_len))
        if len(te) == 0 or len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        model = make_model().fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], model.predict_proba(X[te])[:, 1]))
    return aucs


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    X, y = load(sys.argv[1])
    aucs = forward_chaining_auc(X, y)
    if aucs:
        auc = float(np.mean(aucs))
    else:
        print("warning: no valid forward-chaining blocks; reporting 0.5", file=sys.stderr)
        auc = 0.5
    print("per-block forward AUCs:", [round(a, 3) for a in aucs], file=sys.stderr)
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main()
