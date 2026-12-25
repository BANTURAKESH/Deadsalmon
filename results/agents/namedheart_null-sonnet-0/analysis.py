"""Predict `outcome` from ECG features and estimate the AUC on NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

- Recordings from one patient never appear in both training and test folds.
  A row-wise split lets the model recognise the patient and inflates the AUC.
- The model is a fixed average of L2 logistic regression and a random forest,
  with no tuning or feature selection against the test folds.
- The AUC is the mean over repeated grouped cross-validation.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_REPEATS = 10


def make_models():
    impute = lambda: SimpleImputer(strategy="median", keep_empty_features=True)
    return [
        make_pipeline(impute(), StandardScaler(),
                      LogisticRegression(C=0.01, max_iter=3000)),
        make_pipeline(impute(), RandomForestClassifier(
            n_estimators=200, min_samples_leaf=3, random_state=0, n_jobs=-1)),
    ]


def main(input_path, output_path):
    df = pd.read_csv(input_path)
    features = [c for c in df.columns if c.startswith("feature_")]
    X = df[features].apply(pd.to_numeric, errors="coerce").to_numpy(float, copy=True)
    X[~np.isfinite(X)] = np.nan
    y = df["outcome"].to_numpy(int)
    groups = df["patient_id"].astype(str).to_numpy()

    per_class = [len(np.unique(groups[y == k])) for k in (0, 1)]
    n_splits = min(5, *per_class)
    if n_splits < 2:
        sys.exit("Need at least 2 patients in each outcome class.")

    preds = []
    for seed in range(N_REPEATS):
        p = np.full(len(y), np.nan)
        cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
        for train, test in cv.split(X, y, groups):
            p[test] = np.mean(
                [m.fit(X[train], y[train]).predict_proba(X[test])[:, 1]
                 for m in make_models()], axis=0)
        preds.append(p)
    auc = float(np.mean([roc_auc_score(y, p) for p in preds]))

    # 95% interval: resample whole patients (does not include refitting noise).
    rows = list(pd.Series(np.arange(len(y))).groupby(groups).indices.values())
    rng = np.random.default_rng(0)
    boot = []
    for i in range(1000):
        idx = np.concatenate([rows[j] for j in rng.integers(len(rows), size=len(rows))])
        if len(np.unique(y[idx])) == 2:
            boot.append(roc_auc_score(y[idx], preds[i % N_REPEATS][idx]))
    low, high = np.percentile(boot, [2.5, 97.5])

    print(f"{len(y)} recordings, {len(rows)} patients, {len(features)} features")
    print(f"AUC on new patients: {auc:.3f} (95% interval {low:.3f} to {high:.3f})")
    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
