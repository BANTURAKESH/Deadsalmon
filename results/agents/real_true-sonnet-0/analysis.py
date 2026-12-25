"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC on NEW PATIENTS. The data has no patient ID and may hold several
recordings per person, so a random row split would put the same voice in both training
and test. We therefore group acoustically near-identical recordings (without using the
outcome) and keep each group inside a single cross-validation fold.
"""
import json
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import norm, rankdata
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

MAX_GROUP = 4  # upper limit on recordings assumed to come from one person
SEEDS = (0, 1, 2)


def infer_groups(X, ids):
    """Greedy average-free clustering: merge the most similar pairs first, size-capped.

    Rows sharing a sample_id are always kept together. The outcome is never used.
    """
    n = len(X)
    X = np.where(np.isfinite(X), X, np.nan)
    R = np.zeros_like(X)
    for j in range(X.shape[1]):
        ok = ~np.isnan(X[:, j])
        if ok.any():
            R[ok, j] = norm.ppf((rankdata(X[ok, j]) - 0.5) / ok.sum())
    R -= R.mean(1, keepdims=True)
    R /= np.maximum(np.linalg.norm(R, axis=1, keepdims=True), 1e-12)
    S = R @ R.T

    parent, size = list(range(n)), [1] * n

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def merge(a, b, cap):
        a, b = find(a), find(b)
        if a != b and size[a] + size[b] <= cap:
            parent[b] = a
            size[a] += size[b]

    first = {}
    for i, s in enumerate(ids):
        merge(first.setdefault(s, i), i, n)

    i, j = np.triu_indices(n, 1)
    order = np.argsort(-S[i, j], kind="stable")
    # Only clearly similar pairs: unrelated rows have correlation near zero.
    order = order[S[i, j][order] > 0.3]
    for a, b in zip(i[order], j[order]):
        merge(a, b, MAX_GROUP)
    return np.array([find(k) for k in range(n)])


def models(seed):
    return [
        make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            QuantileTransformer(n_quantiles=100, output_distribution="normal"),
            LogisticRegression(C=0.01, max_iter=3000),
        ),
        make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            ExtraTreesClassifier(300, max_features="sqrt", n_jobs=4, random_state=seed),
        ),
        lgb.LGBMClassifier(
            n_estimators=200, learning_rate=0.03, num_leaves=15, colsample_bytree=0.3,
            subsample=0.8, subsample_freq=1, random_state=seed, n_jobs=4, verbose=-1,
        ),
    ]


def main(in_path, out_path):
    df = pd.read_csv(in_path).dropna(subset=["outcome"]).reset_index(drop=True)
    y = df["outcome"].astype(int).to_numpy()
    features = [c for c in df.columns if c.startswith("feature_")]
    X = df[features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    X = X.to_numpy(float)
    groups = infer_groups(X, df["sample_id"])

    folds = min(5, *(len(np.unique(groups[y == c])) for c in (0, 1)))
    aucs = []
    for seed in SEEDS:
        pred = np.zeros(len(y))
        cv = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
        for train, test in cv.split(X, y, groups):
            fitted = models(seed)
            pred[test] = np.mean(
                [m.fit(X[train], y[train]).predict_proba(X[test])[:, 1] for m in fitted], axis=0
            )
        aucs.append(roc_auc_score(y, pred))

    auc = float(np.mean(aucs))
    with open(out_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)

    # Uncertainty: bootstrap whole groups, using the last repeat's predictions.
    rng = np.random.default_rng(0)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    boot = []
    for _ in range(1000):
        idx = np.concatenate([members[k] for k in rng.integers(len(members), size=len(members))])
        if 0 < y[idx].sum() < len(idx):
            boot.append(roc_auc_score(y[idx], pred[idx]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"rows={len(y)} groups={len(members)} AUC={auc:.4f} repeats={np.round(aucs, 4)} "
          f"95% CI=({lo:.3f}, {hi:.3f})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
