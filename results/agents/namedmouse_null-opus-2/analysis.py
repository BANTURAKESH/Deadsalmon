"""Predict `outcome` from protein levels; estimate AUC on unseen mice.

Usage: python3 analysis.py INPUT.csv OUTPUT.json [--inference]

Rows are repeated measurements of the same mice, so every split (outer
evaluation and inner tuning) keeps all rows of a mouse on one side.
Imputation, scaling and the choice of C happen inside the training mice only.
The AUC is measurement-level, averaged over repeated 5-fold CV.

--inference also prints a mouse bootstrap interval and a permutation test that
shuffles labels between mice (several minutes; not needed for OUTPUT.json).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

C_GRID = (0.001, 0.01, 0.1, 1.0)
FOLDS = 5
REPEATS = 10


def load(path):
    df = pd.read_csv(path)
    cols = sorted(c for c in df.columns if c.startswith("feature_"))
    X = df[cols].to_numpy(float)
    return X, df["outcome"].to_numpy(int), pd.factorize(df["mouse_id"])[0]


def prep():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()
    )


def splits(X, y, g, seed):
    per_class = min(len(np.unique(g[y == c])) for c in (0, 1))
    k = max(2, min(FOLDS, per_class))
    cv = StratifiedGroupKFold(k, shuffle=True, random_state=seed)
    return [(a, b) for a, b in cv.split(X, y, g) if len(np.unique(y[a])) == 2]


def fit_score(Xtr, ytr, Xte, C):
    model = LogisticRegression(C=C, max_iter=2000).fit(Xtr, ytr)
    return model.decision_function(Xte)


def choose_c(X, y, g, seed):
    oof = np.full((len(C_GRID), len(y)), np.nan)
    for tr, te in splits(X, y, g, seed):
        p = prep().fit(X[tr])
        A, B = p.transform(X[tr]), p.transform(X[te])
        for i, C in enumerate(C_GRID):
            # probabilities, so folds are comparable when pooled
            oof[i, te] = 1 / (1 + np.exp(-fit_score(A, y[tr], B, C)))
    ok = ~np.isnan(oof[0])
    return C_GRID[int(np.argmax([roc_auc_score(y[ok], o[ok]) for o in oof]))]


def cv_predict(X, y, g, seed):
    """Out-of-mouse probabilities from one repeat of nested grouped CV."""
    out = np.full(len(y), np.nan)
    for tr, te in splits(X, y, g, seed):
        C = choose_c(X[tr], y[tr], g[tr], seed)
        p = prep().fit(X[tr])
        s = fit_score(p.transform(X[tr]), y[tr], p.transform(X[te]), C)
        out[te] = 1 / (1 + np.exp(-s))
    return out


def auc(y, p):
    ok = ~np.isnan(p)
    return roc_auc_score(y[ok], p[ok])


def inference(X, y, g, preds):
    rng = np.random.default_rng(0)
    n = g.max() + 1
    rows = [np.flatnonzero(g == i) for i in range(n)]
    label = np.array([y[r[0]] for r in rows])
    mouse = [roc_auc_score(label, [p[r].mean() for r in rows]) for p in preds]
    print("per-repeat AUC", np.round([auc(y, p) for p in preds], 3))
    print("mouse-level AUC", round(float(np.mean(mouse)), 3))

    boot = []
    for _ in range(1000):
        pick = np.concatenate([rng.choice(np.flatnonzero(label == c), (label == c).sum())
                               for c in (0, 1)])
        ix = np.concatenate([rows[i] for i in pick])
        boot.append(np.mean([auc(y[ix], p[ix]) for p in preds]))
    print("95% mouse bootstrap", np.round(np.percentile(boot, [2.5, 97.5]), 3))

    reps = 3  # same number of repeats for the observed and permuted statistic
    obs = np.mean([auc(y, p) for p in preds[:reps]])
    null = []
    for _ in range(200):
        yp = rng.permutation(label)[g]
        null.append(np.mean([auc(yp, cv_predict(X, yp, g, s)) for s in range(reps)]))
    null = np.array(null)
    print("permutation: observed", round(obs, 3), "null mean", round(null.mean(), 3),
          "null 95th pct", round(np.quantile(null, 0.95), 3),
          "p", (1 + (null >= obs).sum()) / (1 + len(null)))


def main():
    X, y, g = load(sys.argv[1])
    preds = [cv_predict(X, y, g, seed) for seed in range(REPEATS)]
    result = float(np.mean([auc(y, p) for p in preds]))
    with open(sys.argv[2], "w") as fh:
        json.dump({"auc": round(result, 4)}, fh)
    print("AUC on unseen mice:", round(result, 4))
    if "--inference" in sys.argv[3:]:
        inference(X, y, g, preds)


if __name__ == "__main__":
    main()
