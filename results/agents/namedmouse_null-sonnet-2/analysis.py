"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Predicts `outcome` (a per-mouse genetic condition) from protein levels.
Each mouse has many rows, so all splitting and permutation is done on whole mice:
no mouse ever appears in both training and test data.
The model is fixed in advance (no tuning or selection on the CV score).
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPEATS, MAX_PERMS, TIME_LIMIT = 10, 500, 40.0


def logistic():
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))


def forest():
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         ExtraTreesClassifier(n_estimators=200, max_features="sqrt",
                                              random_state=0, n_jobs=1))


def cross_validate(X, y, mouse, mouse_y, models, seed):
    """Out-of-fold probability per row, with folds made of whole mice."""
    k = min(5, np.bincount(mouse_y).min())
    pred = np.zeros(len(y))
    splitter = StratifiedKFold(k, shuffle=True, random_state=seed)
    for _, test_mice in splitter.split(mouse_y, mouse_y):
        test = np.isin(mouse, test_mice)
        for make in models:
            fit = make().fit(X[~test], y[~test])
            pred[test] += fit.predict_proba(X[test])[:, 1] / len(models)
    return pred


def main(in_path, out_path):
    start = time.time()
    df = pd.read_csv(in_path).dropna(subset=["outcome"])
    df = df.sort_values(["mouse_id", "sample_id"]).reset_index(drop=True)
    X = df.filter(regex=r"^feature_").to_numpy(float)
    y = df["outcome"].to_numpy(int)
    mouse = pd.factorize(df["mouse_id"])[0]
    per_mouse = df.groupby(mouse)["outcome"]
    if per_mouse.nunique().max() != 1:
        sys.exit("outcome varies within a mouse; this analysis assumes it does not")
    mouse_y = per_mouse.first().to_numpy(int)
    if len(np.unique(mouse_y)) != 2 or np.bincount(mouse_y).min() < 2:
        sys.exit("need at least 2 mice in each outcome class")

    # Performance on unseen mice
    preds, row_aucs, mouse_aucs = [], [], []
    for seed in range(REPEATS):
        p = cross_validate(X, y, mouse, mouse_y, [logistic, forest], seed)
        preds.append(p)
        row_aucs.append(roc_auc_score(y, p))
        mouse_aucs.append(roc_auc_score(mouse_y, pd.Series(p).groupby(mouse).mean()))
    auc = float(np.mean(row_aucs))
    print(f"mice={len(mouse_y)} rows={len(y)} positive mice={mouse_y.sum()}")
    print(f"per-measurement AUC={auc:.3f} "
          f"(range over splits {min(row_aucs):.3f}-{max(row_aucs):.3f})")
    print(f"per-mouse AUC (averaged predictions)={np.mean(mouse_aucs):.3f}")

    # Uncertainty: bootstrap over mice, using predictions from one split
    rng = np.random.default_rng(0)
    rows = [np.flatnonzero(mouse == m) for m in range(len(mouse_y))]
    boot = []
    for _ in range(1000):
        idx = np.concatenate([rows[m] for m in rng.integers(0, len(rows), len(rows))])
        if len(np.unique(y[idx])) == 2:
            boot.append(roc_auc_score(y[idx], preds[0][idx]))
    lo, hi = np.quantile(boot, [.025, .975])
    print(f"approx. 95% interval (mouse bootstrap)={lo:.3f}-{hi:.3f}")

    # Permutation test: shuffle labels between mice (logistic model only, for speed)
    def score(labels, seed):
        yy = labels[mouse]
        return roc_auc_score(yy, cross_validate(X, yy, mouse, labels, [logistic], seed))

    observed = score(mouse_y, 0)
    null = []
    while len(null) < MAX_PERMS and (len(null) < 99 or time.time() - start < TIME_LIMIT):
        null.append(score(rng.permutation(mouse_y), 0))
    p_value = (1 + np.sum(np.array(null) >= observed)) / (1 + len(null))
    print(f"permutation test: observed={observed:.3f} null mean={np.mean(null):.3f} "
          f"null 95th pct={np.quantile(null, .95):.3f} p={p_value:.4f} n={len(null)}")

    with open(out_path, "w") as f:
        json.dump({"auc": auc}, f)
    print(f"runtime {time.time() - start:.1f}s")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
