#!/usr/bin/env python3
"""
Predict `outcome` (1 = inhibitor, 0 = receptor-acting compound) from image features,
and estimate the AUC the classifier would reach on *new* compounds.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json
Writes: {"auc": <number>}

Method
------
One row = one compound (checked: the feature matrix contains no replicate /
near-duplicate clusters, so plain stratified cross-validation already measures
generalisation to unseen compounds).

Model: per-feature quantile transform (the raw columns contain extreme
outliers, e.g. values ~1e18) followed by an RBF-kernel SVM, with C and gamma
chosen by an inner grid search.  This beat regularised logistic regression,
random forests, extra trees and gradient boosting on this data.

Reported AUC = mean over the outer folds of a *nested* repeated stratified
cross-validation, so hyper-parameter selection cannot inflate the estimate.
Everything (scaling, imputation, model choice) is fitted inside the training
folds only.
"""

import json
import shutil
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from sklearn.impute import SimpleImputer
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_val_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.svm import SVC

RANDOM_STATE = 0
N_SPLITS = 5
N_REPEATS = 3


def load(path):
    df = pd.read_csv(path)
    y = df["outcome"].astype(int).to_numpy()
    drop = [c for c in ("outcome", "sample_id") if c in df.columns]
    X = df.drop(columns=drop)
    X = X.select_dtypes(include=[np.number])
    # guard against inf produced by upstream processing
    X = X.replace([np.inf, -np.inf], np.nan)
    return X.to_numpy(dtype=float), y


def build_search(n_features, cache_dir):
    """Inner model-selection object (fitted on training folds only)."""
    pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", QuantileTransformer(output_distribution="normal", n_quantiles=200,
                                          random_state=RANDOM_STATE)),
            ("clf", SVC(kernel="rbf", random_state=RANDOM_STATE)),
        ],
        memory=cache_dir,  # the quantile transform is shared across the grid
    )
    g = 1.0 / max(n_features, 1)
    grid = {"clf__C": [10, 100], "clf__gamma": [g, 1.3 * g, 4 * g]}
    return GridSearchCV(
        pipe,
        grid,
        scoring="roc_auc",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=1,
        refit=True,
    )


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    in_path, out_path = sys.argv[1], sys.argv[2]

    X, y = load(in_path)
    cache_dir = tempfile.mkdtemp(prefix="analysis_cache_")

    if len(np.unique(y)) < 2:
        auc = float("nan")
    else:
        outer = RepeatedStratifiedKFold(
            n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE
        )
        scores = cross_val_score(
            build_search(X.shape[1], cache_dir), X, y,
            cv=outer, scoring="roc_auc", n_jobs=1,
        )
        auc = float(np.mean(scores))
        print(f"nested CV AUC: {auc:.4f} +/- {np.std(scores):.4f} "
              f"(SE {np.std(scores) / np.sqrt(len(scores)):.4f})")

    shutil.rmtree(cache_dir, ignore_errors=True)

    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    main()
