"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

AUC for predicting `outcome` on NEW patients. All recordings of a patient stay in
the same fold. The model is fixed in advance (no tuning or model picking on the
scores that are reported), and all preprocessing is fitted on training folds only.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_REPEATS = 5
N_FOLDS = 5


def fit_predict(X_train, y_train, X_test, seed):
    """Average of a ridge logistic regression and an extra-trees forest."""
    models = [
        make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                      StandardScaler(),
                      LogisticRegression(C=0.001, max_iter=5000)),
        make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                      ExtraTreesClassifier(n_estimators=300, min_samples_leaf=3,
                                           max_features="sqrt", n_jobs=-1,
                                           random_state=seed)),
    ]
    return np.mean([m.fit(X_train, y_train).predict_proba(X_test)[:, 1]
                    for m in models], axis=0)


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    features = [c for c in data.columns if c.startswith("feature_")]
    X = data[features].replace([np.inf, -np.inf], np.nan).to_numpy(float)
    y = data["outcome"].to_numpy(int)
    groups = data["patient_id"].astype(str).to_numpy()

    # Need at least as many patients per class as folds.
    per_class = [len(np.unique(groups[y == k])) for k in (0, 1)]
    n_folds = max(2, min(N_FOLDS, *per_class))

    aucs = []
    for seed in range(N_REPEATS):
        pred = np.zeros(len(y))
        cv = StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed)
        for train, test in cv.split(X, y, groups):
            pred[test] = fit_predict(X[train], y[train], X[test], seed)
        aucs.append(roc_auc_score(y, pred))

    with open(output_path, "w") as f:
        json.dump({"auc": float(np.mean(aucs))}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
