#!/usr/bin/env python3
"""Estimate out-of-sample AUC from gene expression with grouped CV."""
import argparse
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def estimate_auc(path):
    df = pd.read_csv(path)
    if "outcome" not in df:
        raise ValueError("input must contain an outcome column")
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    if not gene_cols:
        raise ValueError("input must contain gene_* columns")
    X = df[gene_cols].to_numpy(dtype=float)
    y = df["outcome"].to_numpy(dtype=int)
    if len(np.unique(y)) != 2:
        raise ValueError("outcome must contain both classes")

    # Samples with near-identical expression profiles are treated as one patient.
    # If deadsalmon is unavailable, use row-level CV as a portable fallback.
    try:
        from deadsalmon import find_groups
        groups = np.asarray(find_groups(X).groups)
    except Exception:
        groups = np.arange(len(y))

    # Feature selection and scaling are refit inside every training fold.
    k = min(100, X.shape[1])
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        SelectKBest(score_func=f_classif, k=k),
        StandardScaler(),
        LogisticRegression(C=0.1, class_weight="balanced", max_iter=1500,
                           solver="liblinear", random_state=17),
    )
    repeat_aucs = []
    for seed in (17, 29, 43, 71, 101):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        pred = np.full(len(y), np.nan)
        for train, test in cv.split(X, y, groups):
            model.fit(X[train], y[train])
            pred[test] = model.predict_proba(X[test])[:, 1]
        if np.isnan(pred).any():
            raise RuntimeError("cross-validation did not predict every sample")
        repeat_aucs.append(roc_auc_score(y, pred))
    return float(np.mean(repeat_aucs))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_csv")
    parser.add_argument("output_json")
    args = parser.parse_args()
    auc = estimate_auc(args.input_csv)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
