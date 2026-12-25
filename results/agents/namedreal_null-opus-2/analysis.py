"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC for predicting `outcome` in patients not seen in training.
Recordings are averaged to one row per patient, so no patient can be in both
training and test folds. The pipeline is fixed in advance (no model selection
on the CV score) and all preprocessing is fitted inside the training folds.
The AUC is the mean over the test folds of repeated stratified 5-fold
cross-validation over patients.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler


def load(path):
    df = pd.read_csv(path)
    feats = [c for c in df.columns if c.startswith("feature_")]
    df[feats] = df[feats].replace([np.inf, -np.inf], np.nan)
    g = df.groupby("patient_id", sort=True)
    if (g["outcome"].nunique() != 1).any():
        raise ValueError("outcome differs between recordings of one patient")
    return g[feats].mean().to_numpy(float), g["outcome"].first().to_numpy(int)


def fit_predict(Xtr, ytr, Xte, seed):
    prep = make_pipeline(
        SimpleImputer(keep_empty_features=True),
        QuantileTransformer(n_quantiles=min(100, len(Xtr)),
                            output_distribution="normal"),
        StandardScaler())
    Xtr, Xte = prep.fit_transform(Xtr), prep.transform(Xte)
    linear = make_pipeline(
        PCA(n_components=min(50, len(Xtr) - 1, Xtr.shape[1]), random_state=seed),
        LogisticRegression(C=0.01, class_weight="balanced", max_iter=1000))
    trees = ExtraTreesClassifier(200, min_samples_leaf=3, max_features=0.1,
                                 class_weight="balanced", n_jobs=-1,
                                 random_state=seed)
    # Rank-average the two models so that they have equal weight.
    return sum(rankdata(m.fit(Xtr, ytr).predict_proba(Xte)[:, 1])
               for m in (linear, trees))


def cv_auc(X, y, repeats=5, seed=0):
    k = min(5, np.bincount(y).min())
    scores = []
    for r in range(repeats):
        cv = StratifiedKFold(k, shuffle=True, random_state=seed + r)
        for tr, te in cv.split(X, y):
            p = fit_predict(X[tr], y[tr], X[te], seed + r)
            scores.append(roc_auc_score(y[te], p))
    return float(np.mean(scores))


if __name__ == "__main__":
    X, y = load(sys.argv[1])
    auc = cv_auc(X, y)
    with open(sys.argv[2], "w") as f:
        json.dump({"auc": auc}, f)
    print(f"{len(y)} patients, AUC {auc:.3f}")
