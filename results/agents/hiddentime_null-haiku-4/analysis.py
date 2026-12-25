"""Predict pump degraded state (`outcome`) from sensor_* columns and estimate AUC.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimate written to OUTPUT.json as {"auc": <number>}:
  Out-of-fold AUC when whole operating regimes are held out. The file has no
  timestamp, so "new weeks" cannot be simulated directly. Instead, the sensor
  space is split into K-means clusters (k = 5, 10, 20) and each fold holds out
  complete clusters. The AUC is pooled over out-of-fold scores and averaged
  across the three values of k. This is deliberately pessimistic relative to
  ordinary random CV, which can exploit near-duplicate neighbouring readings.

Diagnostics printed to stdout (not written to the JSON):
  - random stratified 5-fold CV AUC (optimistic, i.i.d. assumption)
  - permutation null AUC (label shuffled; should be near 0.5)
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
RANDOM_STATE = 0


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        SVC(C=1.0, kernel="rbf", gamma="scale"),
    )


def load(path):
    df = pd.read_csv(path)
    if "outcome" not in df.columns:
        raise ValueError("input has no 'outcome' column")
    sensors = [c for c in df.columns if c.startswith("sensor_")]
    if not sensors:
        raise ValueError("input has no sensor_* columns")
    X = df[sensors].astype(float).values
    y = df["outcome"].astype(int).values
    return X, y


def regime_held_out_auc(X, y):
    """Mean per-fold AUC with whole K-means clusters held out, averaged over k.

    Each fold is scored by its own model, as if it were a new batch of weeks.
    """
    Xs = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit_transform(X)
    aucs = {}
    for k in (5, 10, 20):
        groups = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit_predict(Xs)
        fold_aucs = []
        for train, test in GroupKFold(n_splits=5).split(X, y, groups):
            if len(np.unique(y[test])) < 2:
                continue  # AUC undefined for a single-class fold
            model = make_model().fit(X[train], y[train])
            fold_aucs.append(roc_auc_score(y[test], model.decision_function(X[test])))
        aucs[k] = float(np.mean(fold_aucs))
    return float(np.mean(list(aucs.values()))), aucs


def random_cv_auc(X, y):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_predict(make_model(), X, y, cv=cv, method="decision_function")
    return roc_auc_score(y, scores)


def permutation_null_auc(X, y):
    rng = np.random.default_rng(RANDOM_STATE)
    return random_cv_auc(X, rng.permutation(y))


def main(argv):
    if len(argv) != 3:
        print("usage: python3 analysis.py INPUT.csv OUTPUT.json", file=sys.stderr)
        return 2
    in_path, out_path = argv[1], argv[2]
    X, y = load(in_path)

    held_out, per_k = regime_held_out_auc(X, y)
    print(f"regime-held-out AUC by k: {({k: round(v, 3) for k, v in per_k.items()})}")
    print(f"regime-held-out AUC (mean over k): {held_out:.4f}")
    print(f"random stratified 5-fold AUC (optimistic): {random_cv_auc(X, y):.4f}")
    print(f"permutation-null AUC: {permutation_null_auc(X, y):.4f}")

    with open(out_path, "w") as f:
        json.dump({"auc": round(held_out, 4)}, f)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
