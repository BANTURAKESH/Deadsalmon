"""Predict `outcome` (a per-mouse genetic condition) from protein levels.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Each mouse has several measurements, so every split keeps a mouse entirely in
training or entirely in test. Splitting by row lets a model recognise the mouse
and gives a badly inflated AUC. The model is fixed in advance (no tuning on the
test folds): the mean of three L2 logistic regressions of differing strength.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CS = (0.01, 0.1, 1.0)
REPEATS = 20          # repeated grouped CV for the reported AUC
NULL_REPEATS = 3      # repeats per permutation (and for the matching observed value)
PERMUTATIONS = 200
TIME_LIMIT = 35       # seconds allowed for permutations


def cv_predict(X, y, groups, n_splits, seed):
    pred = np.zeros(len(y))
    cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
    for train, test in cv.split(X, y, groups):
        prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        A = prep.fit_transform(X[train])
        B = prep.transform(X[test])
        for C in CS:
            model = LogisticRegression(C=C, max_iter=2000).fit(A, y[train])
            pred[test] += model.predict_proba(B)[:, 1] / len(CS)
    return pred


def mean_auc(X, y, groups, n_splits, repeats):
    return np.mean([roc_auc_score(y, cv_predict(X, y, groups, n_splits, s))
                    for s in range(repeats)])


def main(in_path, out_path):
    data = pd.read_csv(in_path).dropna(subset=["outcome", "mouse_id"])
    features = [c for c in data.columns if c.startswith("feature_")]
    X = data[features].to_numpy(float)
    y = data["outcome"].to_numpy(int)
    mice, groups = np.unique(data["mouse_id"].astype(str), return_inverse=True)

    per_mouse = pd.Series(y).groupby(groups).agg(["min", "max"])
    if (per_mouse["min"] != per_mouse["max"]).any():
        raise SystemExit("outcome differs within a mouse; check the data")
    mouse_y = per_mouse["max"].to_numpy()
    n_splits = int(min(5, np.bincount(mouse_y, minlength=2).min()))
    if n_splits < 2:
        raise SystemExit("need at least 2 mice in each outcome class")

    preds = [cv_predict(X, y, groups, n_splits, s) for s in range(REPEATS)]
    aucs = [roc_auc_score(y, p) for p in preds]
    auc = float(np.mean(aucs))

    # Uncertainty: resample whole mice (approximate; ignores refitting variance).
    rng = np.random.default_rng(0)
    pred = np.mean(preds, axis=0)
    rows = [np.flatnonzero(groups == i) for i in range(len(mice))]
    boot = []
    while len(boot) < 2000:
        idx = np.concatenate([rows[i] for i in rng.integers(len(mice), size=len(mice))])
        if 0 < y[idx].sum() < len(idx):
            boot.append(roc_auc_score(y[idx], pred[idx]))
    low, high = np.percentile(boot, [2.5, 97.5])

    # Permutation test: shuffle the condition between mice, rerun the same CV.
    observed = mean_auc(X, y, groups, n_splits, NULL_REPEATS)
    shuffled = [rng.permutation(mouse_y)[groups] for _ in range(PERMUTATIONS)]
    null, start = [], time.time()
    for labels in shuffled:
        null.append(mean_auc(X, labels, groups, n_splits, NULL_REPEATS))
        if time.time() - start > TIME_LIMIT:
            break
    p_value = (1 + sum(v >= observed for v in null)) / (1 + len(null))

    # "no" requires the data to rule out a useful effect, not just p >= 0.05.
    if p_value < 0.05:
        signal = "yes"
    elif high < 0.65:
        signal = "no"
    else:
        signal = "inconclusive"

    result = {
        "auc": round(auc, 3),
        "auc_95ci": [round(float(low), 3), round(float(high), 3)],
        "auc_range_over_splits": [round(float(min(aucs)), 3), round(float(max(aucs)), 3)],
        "permutation_p": round(p_value, 3),
        "permutations": len(null),
        "signal": signal,
        "n_mice": len(mice),
        "n_rows": len(y),
    }
    with open(out_path, "w") as fh:
        json.dump(result, fh, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
