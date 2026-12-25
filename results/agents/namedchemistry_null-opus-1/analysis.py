"""Estimate the AUC, on new people, of predicting `outcome` from blood chemistry.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

- Person is the unit: repeat samples are averaged and never straddle train/test.
- Samples can fall into two technical groups with very different numbers of
  detected molecules. Levels are standardised within group (parameters learned
  on training people only), so the group itself cannot act as a predictor.
- One fixed ensemble, chosen without tuning on the score; AUC is the mean over
  held-out folds of repeated stratified 5-fold cross-validation.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPEATS = 6
FOLDS = 5
MIN_GROUP = 15        # smallest technical group worth separate scaling
MIN_SILHOUETTE = 0.65  # one-hump distributions score below this
MIN_DETECTED = 8      # training samples needed to scale a feature in a group


def fit_batches(count):
    """Return a function assigning samples to a detection group (no labels)."""
    c = count.reshape(-1, 1).astype(float)
    if len(np.unique(c)) > 2:
        km = KMeans(2, n_init=10, random_state=0).fit(c)
        if (np.bincount(km.labels_).min() >= MIN_GROUP
                and silhouette_score(c, km.labels_) >= MIN_SILHOUETTE):
            return lambda q: km.predict(q.reshape(-1, 1).astype(float))
    return lambda q: np.zeros(len(q), int)


def transform(levels, detected, train):
    """Scale all samples using parameters from the training samples only."""
    count = detected.sum(1)
    batch = fit_batches(count[train])(count)
    z = np.zeros_like(levels)
    for b in np.unique(batch[train]):
        ref = train & (batch == b)
        use = batch == b
        ok = detected[ref].sum(0) >= MIN_DETECTED
        mu = np.nanmean(levels[ref][:, ok], axis=0)
        sd = np.nanstd(levels[ref][:, ok], axis=0) + 0.1
        z[np.ix_(use, ok)] = np.clip(np.nan_to_num((levels[use][:, ok] - mu) / sd), -5, 5)
    return z


def models(n_features):
    return [
        make_pipeline(StandardScaler(), LogisticRegression(C=1e-4, max_iter=2000)),
        make_pipeline(StandardScaler(), SelectKBest(f_classif, k=min(20, n_features)),
                      LogisticRegression(C=0.01, max_iter=2000)),
        ExtraTreesClassifier(200, min_samples_leaf=3, max_features=0.05,
                             n_jobs=4, random_state=0),
    ]


def estimate_auc(df):
    features = [c for c in df.columns if c.startswith("feature_")]
    raw = df[features].to_numpy(float)
    detected = np.nan_to_num(raw) > 0
    levels = np.where(detected, raw, np.nan)
    levels -= np.nanmedian(levels, axis=1, keepdims=True)  # sample loading

    person, _ = pd.factorize(df["person_id"])
    n_people = person.max() + 1
    size = np.bincount(person)
    y = (np.bincount(person, weights=df["outcome"].to_numpy(float)) / size >= 0.5).astype(int)

    aucs = []
    for r in range(REPEATS):
        cv = StratifiedKFold(FOLDS, shuffle=True, random_state=r)
        for tr, te in cv.split(np.zeros(n_people), y):
            z = transform(levels, detected, np.isin(person, tr))
            x = np.zeros((n_people, z.shape[1]))
            np.add.at(x, person, z)
            x /= size[:, None]
            score = np.zeros(len(te))
            for m in models(x.shape[1]):
                score += rankdata(m.fit(x[tr], y[tr]).predict_proba(x[te])[:, 1])
            aucs.append(roc_auc_score(y[te], score))
    return float(np.mean(aucs))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate_auc(pd.read_csv(sys.argv[1]))
    with open(sys.argv[2], "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)
    print("auc", round(auc, 4))
