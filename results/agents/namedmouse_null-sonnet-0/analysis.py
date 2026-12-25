"""Predict `outcome` from protein levels and estimate the AUC on NEW mice.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Each mouse contributes many measurements and has a single outcome, so every split
keeps all rows of a mouse on the same side. Otherwise a model can recognise the
individual mouse and look far better than it is on new animals.
"""
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
SEED = 0
TIME_BUDGET = 40  # seconds; stops the optional repeats/permutations early


def models():
    """Fixed in advance (no tuning or model picking on the scores we report)."""
    def imputer():
        return SimpleImputer(strategy="median", keep_empty_features=True)

    return [
        make_pipeline(imputer(), StandardScaler(),
                      LogisticRegression(C=0.01, max_iter=5000)),
        make_pipeline(imputer(), ExtraTreesClassifier(
            n_estimators=150, min_samples_leaf=5, max_features="sqrt",
            random_state=SEED, n_jobs=1)),
    ]


def oof_predict(X, y, groups, n_splits, seed, estimators):
    """Out-of-fold probabilities, with whole mice held out."""
    pred = np.zeros(len(y))
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train, test in cv.split(X, y, groups):
        pred[test] = np.mean(
            [m.fit(X[train], y[train]).predict_proba(X[test])[:, 1]
             for m in estimators], axis=0)
    return pred


def main(in_path, out_path):
    start = time.time()
    df = pd.read_csv(in_path).dropna(subset=["outcome", "mouse_id"])
    features = [c for c in df.columns if c.startswith("feature_")]
    X = df[features].to_numpy(float)
    X[~np.isfinite(X)] = np.nan
    y = df["outcome"].to_numpy(int)
    groups = pd.factorize(df["mouse_id"])[0]

    per_mouse = pd.Series(y).groupby(groups).agg(["min", "max"])
    if (per_mouse["min"] != per_mouse["max"]).any():
        print("warning: some mice have more than one outcome value")
    mouse_y = per_mouse["max"].to_numpy()
    n_minority = int(np.bincount(mouse_y, minlength=2).min())
    if n_minority < 2:
        sys.exit("need at least 2 mice in each class to evaluate on new mice")
    n_splits = min(10, n_minority)

    # Main estimate: repeated grouped cross-validation, scored per measurement.
    preds, aucs = [], []
    for rep in range(5):
        p = oof_predict(X, y, groups, n_splits, SEED + rep, models())
        preds.append(p)
        aucs.append(roc_auc_score(y, p))
        if time.time() - start > TIME_BUDGET / 2:
            break
    auc = float(np.mean(aucs))
    mean_pred = np.mean(preds, axis=0)

    # Uncertainty: bootstrap over mice (not rows).
    rng = np.random.default_rng(SEED)
    rows = [np.flatnonzero(groups == g) for g in range(len(mouse_y))]
    boot = []
    for _ in range(1000):
        idx = np.concatenate([rows[g] for g in rng.integers(0, len(rows), len(rows))])
        if 0 < y[idx].sum() < len(idx):
            boot.append(roc_auc_score(y[idx], mean_pred[idx]))
    low, high = np.percentile(boot, [2.5, 97.5])

    # Secondary: one score per mouse (average over its measurements).
    mouse_score = pd.Series(mean_pred).groupby(groups).mean().to_numpy()
    mouse_auc = roc_auc_score(mouse_y, mouse_score)

    # Permutation test: shuffle outcomes between mice and rerun the same CV.
    # Uses the logistic model alone for speed, for both observed and shuffled.
    linear = models()[:1]
    observed = roc_auc_score(y, oof_predict(X, y, groups, n_splits, SEED, linear))
    null = []
    for _ in range(500):
        y_perm = rng.permutation(mouse_y)[groups]
        p = oof_predict(X, y_perm, groups, n_splits, SEED, linear)
        null.append(roc_auc_score(y_perm, p))
        if time.time() - start > TIME_BUDGET and len(null) >= 99:
            break
    p_value = (1 + sum(n >= observed for n in null)) / (1 + len(null))

    print(f"rows={len(y)} mice={len(mouse_y)} features={len(features)} "
          f"folds={n_splits} repeats={len(aucs)}")
    print(f"AUC on new mice (per measurement): {auc:.3f}  "
          f"95% CI [{low:.3f}, {high:.3f}]  repeat SD {np.std(aucs):.3f}")
    print(f"AUC per mouse (measurements averaged): {mouse_auc:.3f}")
    print(f"permutation test (logistic): observed {observed:.3f}, "
          f"null mean {np.mean(null):.3f}, null 95th pct {np.percentile(null, 95):.3f}, "
          f"p={p_value:.4f} ({len(null)} permutations)")
    print(f"time: {time.time() - start:.1f}s")

    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
