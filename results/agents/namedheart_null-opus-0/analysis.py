"""Estimate the AUC for predicting `outcome` in NEW patients from ECG features.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Patients have several recordings each, so all recordings of a patient are kept in
the same cross-validation fold. (Splitting by recording lets a model recognise the
patient and look up the label, which inflates the AUC.)

The classifier is a fixed average of ridge logistic regression, a random forest
and gradient boosting. Nothing is tuned or selected on the cross-validated score,
and all preprocessing is fitted within the training folds.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import rankdata

N_SPLITS = 5
N_REPEATS = 5


def load(path):
    df = pd.read_csv(path)
    X = df[[c for c in df.columns if c.startswith("feature_")]]
    X = X.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float, copy=True)
    X[~np.isfinite(X)] = np.nan
    y = df["outcome"].to_numpy(dtype=int)
    groups = pd.factorize(df["patient_id"])[0]
    return X, y, groups


def make_models(seed):
    return [
        make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                      StandardScaler(), LogisticRegression(C=0.001, max_iter=2000)),
        make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                      RandomForestClassifier(300, min_samples_leaf=3, n_jobs=4,
                                             random_state=seed)),
        HistGradientBoostingClassifier(max_iter=60, learning_rate=0.05, max_leaf_nodes=8,
                                       max_features=0.1, early_stopping=False,
                                       random_state=seed),
    ]


def fit_predict(X_train, y_train, X_test, seed):
    """Average of the models' within-test-fold ranks."""
    scores = [rankdata(m.fit(X_train, y_train).predict_proba(X_test)[:, 1])
              for m in make_models(seed)]
    return np.mean(scores, axis=0)


def grouped_cv_auc(X, y, groups, n_repeats=N_REPEATS, seed=0):
    """Mean over folds and repeats of the AUC in held-out patients."""
    aucs = []
    for r in range(n_repeats):
        cv = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=seed + r)
        for train, test in cv.split(X, y, groups):
            assert not set(groups[train]) & set(groups[test])
            if len(np.unique(y[test])) < 2 or len(np.unique(y[train])) < 2:
                continue
            pred = fit_predict(X[train], y[train], X[test], seed + r)
            aucs.append(roc_auc_score(y[test], pred))
    return float(np.mean(aucs))


def main():
    X, y, groups = load(sys.argv[1])
    auc = grouped_cv_auc(X, y, groups)
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
    print(f"patient-grouped CV AUC: {auc:.4f}")


if __name__ == "__main__":
    main()
