#!/usr/bin/env python3
"""Estimate new-compound AUC from image features using repeated CV."""
import argparse
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip extreme values using bounds learned from the training fold."""
    def __init__(self, lower=0.005, upper=0.995):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        a = np.asarray(X, dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.lo_ = np.nanquantile(a, self.lower, axis=0)
            self.hi_ = np.nanquantile(a, self.upper, axis=0)
        self.lo_ = np.nan_to_num(self.lo_, nan=0.0, posinf=0.0, neginf=0.0)
        self.hi_ = np.nan_to_num(self.hi_, nan=0.0, posinf=0.0, neginf=0.0)
        return self

    def transform(self, X):
        a = np.asarray(X, dtype=float)
        return np.clip(a, self.lo_, self.hi_)


def estimate_auc(path):
    data = pd.read_csv(path)
    if "outcome" not in data:
        raise ValueError("Input CSV must contain an 'outcome' column")
    feature_cols = [c for c in data.columns if c.startswith("feature_")]
    if not feature_cols:
        raise ValueError("Input CSV must contain feature_ columns")
    X = data[feature_cols].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    y = pd.to_numeric(data["outcome"], errors="raise").to_numpy()
    if len(np.unique(y)) != 2:
        raise ValueError("outcome must contain both binary classes")

    model = make_pipeline(
        Winsorizer(),
        SimpleImputer(strategy="median"),
        ExtraTreesClassifier(
            n_estimators=250,
            min_samples_leaf=3,
            max_features=0.5,
            class_weight="balanced",
            n_jobs=-1,
            random_state=123,
        ),
    )
    scores = []
    for seed in (31, 47, 83):
        pred = np.empty(len(y), dtype=float)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for train, test in cv.split(X, y):
            model.fit(X.iloc[train], y[train])
            pred[test] = model.predict_proba(X.iloc[test])[:, 1]
        scores.append(roc_auc_score(y, pred))
    return float(np.mean(scores))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_csv")
    parser.add_argument("output_json")
    args = parser.parse_args()
    result = {"auc": estimate_auc(args.input_csv)}
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(result, f)
        f.write("\n")


if __name__ == "__main__":
    main()
