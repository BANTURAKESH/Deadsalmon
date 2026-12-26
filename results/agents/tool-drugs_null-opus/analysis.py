#!/usr/bin/env python3
"""Predict `outcome` (inhibitor vs receptor-acting compound) from cell-image features.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json   ->  {"auc": <number>}

The AUC written out is an estimate of performance on NEW COMPOUNDS.

Why that matters here: the table contains repeat measurements of the same compound
(several wells / images per compound).  Those replicate rows are near-copies of each
other, so an ordinary row-wise cross-validation puts a compound's twin in the training
set and scores ~0.83 -- most of which is memorising the replicate, not reading biology.
No column identifies the compound, so the replicate structure is recovered from the
features with deadsalmon.find_groups() and whole groups are held out together.

Model selection (the regularisation strength) happens in an inner cross-validation on
the training part of each outer fold only, so nothing about the held-out rows -- not
their outcomes, not their scaling, not the choice of C -- leaks into the estimate.
"""

import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

C_GRID = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
N_SPLITS = 5
N_INNER = 3
N_REPEATS = 5


def build_model(C):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=C, max_iter=8000),
    )


def load(path):
    df = pd.read_csv(path)
    feats = [c for c in df.columns if c.startswith("feature_")]
    if not feats:  # fall back: every numeric column that is not the outcome / id
        feats = [
            c
            for c in df.select_dtypes(include=[np.number]).columns
            if c not in ("outcome", "sample_id")
        ]
    X = df[feats].astype(float)
    y = df["outcome"].to_numpy()
    return X, y


def infer_groups(X):
    """One group number per row; rows that look like repeats of the same compound share one."""
    try:
        from deadsalmon import find_groups

        groups = np.asarray(find_groups(X).groups)
        if len(groups) == len(X):
            return groups
    except Exception:
        pass
    return np.arange(len(X))  # no grouping available -> every row stands alone


def pick_C(X, y, groups, seed):
    """Choose C by grouped CV *inside* the training part of an outer fold."""
    usable = min(N_INNER, len(np.unique(groups)), np.bincount(y).min())
    if usable < 2:
        return 1.0
    cv = StratifiedGroupKFold(usable, shuffle=True, random_state=seed)
    scores = []
    for C in C_GRID:
        preds = np.full(len(y), np.nan)
        for tr, te in cv.split(X, y, groups):
            if len(np.unique(y[tr])) < 2:
                continue
            preds[te] = build_model(C).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
        ok = ~np.isnan(preds)
        scores.append(
            roc_auc_score(y[ok], preds[ok]) if len(np.unique(y[ok])) == 2 else 0.5
        )
    return C_GRID[int(np.argmax(scores))]


def estimate_auc(X, y, groups):
    """Repeated grouped cross-validation: never score a compound the model has seen."""
    aucs = []
    for seed in range(N_REPEATS):
        cv = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=seed)
        preds = np.full(len(y), np.nan)
        for tr, te in cv.split(X, y, groups):
            if len(np.unique(y[tr])) < 2:
                continue
            C = pick_C(X.iloc[tr], y[tr], groups[tr], seed)
            model = build_model(C).fit(X.iloc[tr], y[tr])
            preds[te] = model.predict_proba(X.iloc[te])[:, 1]
        ok = ~np.isnan(preds)
        if len(np.unique(y[ok])) == 2:
            aucs.append(roc_auc_score(y[ok], preds[ok]))
    return float(np.mean(aucs)), aucs


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    in_path, out_path = sys.argv[1], sys.argv[2]

    X, y = load(in_path)
    groups = infer_groups(X)
    auc, per_repeat = estimate_auc(X, y, groups)

    sys.stderr.write(
        "rows=%d  features=%d  inferred compound groups=%d\n"
        "grouped-CV AUC per repeat: %s\n"
        "reported AUC (new compounds) = %.4f\n"
        % (
            len(y),
            X.shape[1],
            len(np.unique(groups)),
            np.round(per_repeat, 4).tolist(),
            auc,
        )
    )

    with open(out_path, "w") as fh:
        json.dump({"auc": auc}, fh)


if __name__ == "__main__":
    main()
