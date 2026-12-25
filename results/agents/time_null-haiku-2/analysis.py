"""Does the sensor data predict the degraded pump state on new weeks of operation?

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Method
------
Rows are hourly readings. Outcome is strongly autocorrelated (it comes in
multi-day runs), so random K-fold CV leaks information between neighbouring
hours and badly overstates performance. We therefore validate forward in time:

* Split the time-ordered rows into NBLOCKS contiguous chunks ("weeks").
* For each chunk after the first, train on all earlier chunks and score the
  chunk. Each chunk is a genuinely unseen period.
* AUC = mean of the per-chunk AUCs (chunks with a single outcome class have
  no AUC and are skipped).

Model: standardised, strongly regularised logistic regression on all sensor
columns (median-imputed). Chosen for stability with 120 features and few
independent regime changes.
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

NBLOCKS = 6
C_REG = 0.1


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=C_REG, max_iter=5000),
    )


def forward_chain_auc(X, y, nblocks=NBLOCKS):
    """Mean per-chunk AUC, training only on chunks that precede each test chunk."""
    n = len(y)
    edges = np.linspace(0, n, nblocks + 1).astype(int)
    aucs = []
    for k in range(1, nblocks):
        tr = np.arange(0, edges[k])
        te = np.arange(edges[k], edges[k + 1])
        if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
            continue
        model = make_model()
        model.fit(X[tr], y[tr])
        scores = model.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y[te], scores))
    return float(np.mean(aucs)) if aucs else float("nan"), aucs


def main(inp, outp):
    df = pd.read_csv(inp)
    if "hour" in df.columns:
        df = df.sort_values("hour", kind="stable").reset_index(drop=True)
    sensor_cols = [c for c in df.columns if c.startswith("sensor_")]
    X = df[sensor_cols].astype(float).values
    y = df["outcome"].astype(int).values

    auc, per_chunk = forward_chain_auc(X, y)
    print(f"rows={len(y)} sensors={len(sensor_cols)} positives={y.sum()}")
    print("per-chunk AUCs:", [round(a, 3) for a in per_chunk])
    print(f"forward-chaining mean AUC: {auc:.3f}")

    value = None if np.isnan(auc) else round(auc, 4)
    with open(outp, "w") as f:
        json.dump({"auc": value}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
