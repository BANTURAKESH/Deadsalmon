"""Predict `outcome` from voice features and estimate AUC on NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The file has no patient ID, but holds several recordings per patient (about 3).
Splitting by row would put one patient in both training and test data and
inflate the AUC. So recordings are first grouped into inferred patients from
feature similarity alone (the outcome is never used), and cross-validation
keeps each group on one side of every split.

Models and settings are fixed in advance (nothing is tuned on the test folds).
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import norm, rankdata
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler

RECORDINGS_PER_PATIENT = 3  # largest group formed
N_REPEATS = 3


def infer_patients(X):
    """Size-capped average-linkage clustering of recordings. Uses features only."""
    n = len(X)
    X = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(X)
    # Two-valued columns (e.g. sex) cannot differ between recordings of a patient.
    binary = [j for j in range(X.shape[1]) if len(np.unique(X[:, j])) == 2]
    G = norm.ppf((rankdata(X, axis=0) - 0.5) / n)
    G = (G - G.mean(0)) / (G.std(0) + 1e-12)
    D = cdist(G, G, "cityblock")
    if binary:
        D[cdist(X[:, binary], X[:, binary], "cityblock") > 0] = np.inf
    np.fill_diagonal(D, np.inf)

    size = np.ones(n)
    labels = np.arange(n)
    while True:
        a, b = divmod(int(D.argmin()), n)
        if not np.isfinite(D[a, b]):
            return labels
        row = (size[a] * D[a] + size[b] * D[b]) / (size[a] + size[b])
        size[a] += size[b]
        labels[labels == b] = a
        row[size + size[a] > RECORDINGS_PER_PATIENT] = np.inf
        row[[a, b]] = np.inf
        D[a, :] = row
        D[:, a] = row
        D[b, :] = np.inf
        D[:, b] = np.inf


def build_models(seed):
    impute = lambda: SimpleImputer(strategy="median", keep_empty_features=True)
    return [
        make_pipeline(
            impute(),
            QuantileTransformer(output_distribution="normal", n_quantiles=200,
                                random_state=seed),
            StandardScaler(),
            LogisticRegression(C=0.003, class_weight="balanced", max_iter=5000),
        ),
        make_pipeline(
            impute(),
            RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                   max_features="sqrt", n_jobs=-1,
                                   random_state=seed),
        ),
        make_pipeline(
            impute(),
            ExtraTreesClassifier(n_estimators=300, min_samples_leaf=2,
                                 max_features="sqrt", n_jobs=-1,
                                 random_state=seed),
        ),
    ]


def cross_validated_auc(X, y, groups):
    per_class = [len(np.unique(groups[y == c])) for c in (0, 1)]
    n_splits = min(5, *per_class)
    if n_splits < 2:
        raise ValueError("Need at least two patients in each outcome class.")
    aucs = []
    for seed in range(N_REPEATS):
        oof = np.full(len(y), np.nan)
        cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
        for train, test in cv.split(X, y, groups):
            preds = [m.fit(X[train], y[train]).predict_proba(X[test])[:, 1]
                     for m in build_models(seed)]
            oof[test] = np.mean(preds, axis=0)
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs))


def main(input_path, output_path):
    df = pd.read_csv(input_path)
    df = df[df["outcome"].notna()]
    y = df["outcome"].to_numpy().astype(int)
    X = (df.drop(columns=["outcome", "sample_id"], errors="ignore")
           .apply(pd.to_numeric, errors="coerce")
           .replace([np.inf, -np.inf], np.nan)
           .to_numpy(dtype=float))
    groups = infer_patients(X)
    auc = cross_validated_auc(X, y, groups)
    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
    print(f"{len(y)} recordings, {len(np.unique(groups))} inferred patients, "
          f"AUC = {auc:.4f}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
