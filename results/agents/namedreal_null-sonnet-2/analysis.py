"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC for predicting `outcome` in NEW patients from the voice features.
- All recordings of a patient stay in the same fold (no patient is in both train and test).
- Model settings are fixed in advance; scaling and PCA are fitted on training folds only.
- Predictions are averaged over each patient's recordings; AUC is computed over patients.
- The reported AUC is the mean over repeated cross-validation partitions.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_SPLITS, N_REPEATS = 5, 5


def models(seed):
    return [
        make_pipeline(StandardScaler(), PCA(n_components=0.90, svd_solver="full"),
                      LogisticRegression(C=0.01, max_iter=5000)),
        ExtraTreesClassifier(n_estimators=200, min_samples_leaf=3, max_features="sqrt",
                             random_state=seed, n_jobs=-1),
    ]


def out_of_fold(X, y, groups, seed):
    pred = np.zeros(len(y))
    cv = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=seed)
    for train, test in cv.split(X, y, groups):
        probs = [m.fit(X[train], y[train]).predict_proba(X[test])[:, 1] for m in models(seed)]
        pred[test] = np.mean(probs, axis=0)
    return pred


def patient_auc(y, pred, groups):
    patient = pd.DataFrame({"g": groups, "y": y, "p": pred}).groupby("g")[["y", "p"]].mean()
    # If a patient's label varies between recordings, score recordings instead.
    if patient.y.isin([0, 1]).all():
        return roc_auc_score(patient.y, patient.p)
    return roc_auc_score(y, pred)


def cv_auc(X, y, groups, n_repeats=N_REPEATS):
    return float(np.mean([patient_auc(y, out_of_fold(X, y, groups, r), groups)
                          for r in range(n_repeats)]))


def load(path):
    df = pd.read_csv(path)
    features = [c for c in df.columns if c.startswith("feature_")]
    X = df[features].replace([np.inf, -np.inf], np.nan)
    # Median imputation uses no labels; it only matters if a new file has gaps.
    X = X.fillna(X.median()).fillna(0).to_numpy(float)
    return X, df["outcome"].to_numpy(int), df["patient_id"].astype(str).to_numpy()


if __name__ == "__main__":
    auc = cv_auc(*load(sys.argv[1]))
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": auc}, f)
    print(f"AUC (new patients): {auc:.3f}")
