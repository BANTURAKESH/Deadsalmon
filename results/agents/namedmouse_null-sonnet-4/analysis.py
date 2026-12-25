"""Predict `outcome` from protein levels and estimate the AUC on NEW mice.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Each mouse contributes many rows and has one genotype, so rows of a mouse are
never split between training and testing. A row-wise split lets a model
recognise the mouse and look up its label, which inflates the AUC enormously.
The model is fixed in advance (no tuning on the evaluation folds).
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
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPEATS = 10
PERMUTATIONS = 500
PERMUTATION_SECONDS = 15


def linear_model():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.01, max_iter=5000),
    )


def forest_model():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        ExtraTreesClassifier(n_estimators=200, n_jobs=-1, random_state=0),
    )


def out_of_fold(builders, X, y, groups, n_splits, seed):
    """Mean predicted probability of `builders`, each row scored by models
    that never saw its mouse."""
    pred = np.zeros(len(y))
    cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
    for train, test in cv.split(X, y, groups):
        for build in builders:
            model = build().fit(X[train], y[train])
            pred[test] += model.predict_proba(X[test])[:, 1] / len(builders)
    return pred


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    data = data[data["outcome"].notna()]
    X = data.filter(regex=r"^feature_").to_numpy(float)
    y = data["outcome"].to_numpy(int)
    groups = pd.factorize(data["mouse_id"])[0]

    mouse_y = np.array([int(round(y[groups == g].mean())) for g in range(groups.max() + 1)])
    mice_per_class = np.bincount(mouse_y, minlength=2)
    if mice_per_class.min() < 2:
        sys.exit("Need at least 2 mice in each class to evaluate on unseen mice.")
    n_splits = int(min(10, mice_per_class.min()))

    # AUC estimate: repeated mouse-grouped cross-validation.
    preds = [out_of_fold([linear_model, forest_model], X, y, groups, n_splits, s)
             for s in range(REPEATS)]
    aucs = [roc_auc_score(y, p) for p in preds]
    auc = float(np.mean(aucs))

    # Uncertainty: resample whole mice within each class.
    rng = np.random.default_rng(0)
    rows = [np.flatnonzero(groups == g) for g in range(len(mouse_y))]
    boot = []
    for b in range(1000):
        chosen = np.concatenate([rng.choice(np.flatnonzero(mouse_y == c), mice_per_class[c])
                                 for c in (0, 1)])
        idx = np.concatenate([rows[g] for g in chosen])
        boot.append(roc_auc_score(y[idx], preds[b % REPEATS][idx]))
    low, high = np.percentile(boot, [2.5, 97.5])

    # Permutation test: shuffle genotypes between mice (not rows) and redo the
    # cross-validation. Uses the linear model alone so it stays fast.
    observed = np.mean([roc_auc_score(y, out_of_fold([linear_model], X, y, groups, n_splits, s))
                        for s in range(3)])
    start, null = time.time(), []
    while len(null) < PERMUTATIONS and time.time() - start < PERMUTATION_SECONDS:
        y_perm = rng.permutation(mouse_y)[groups]
        p = out_of_fold([linear_model], X, y_perm, groups, n_splits, len(null) % 3)
        null.append(roc_auc_score(y_perm, p))
    p_value = (1 + np.sum(np.array(null) >= observed)) / (1 + len(null))

    print(f"rows={len(y)} mice={len(mouse_y)} folds={n_splits}")
    print(f"AUC on unseen mice: {auc:.3f} (range over repeats {min(aucs):.3f}-{max(aucs):.3f}; "
          f"95% mouse bootstrap {low:.3f}-{high:.3f})")
    print(f"permutation test (linear): AUC {observed:.3f}, p={p_value:.3f}, n={len(null)}")

    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
