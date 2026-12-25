#!/usr/bin/env python3
"""Plate-held-out estimate of gene expression prediction AUC.

Usage: python3 analysis.py INPUT.csv OUTPUT.json
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def estimate_auc(path):
    data = pd.read_csv(path)
    if "outcome" not in data:
        raise ValueError("Input must contain an outcome column")
    gene_cols = [c for c in data.columns if c.startswith("gene_")]
    if not gene_cols:
        raise ValueError("No gene_ columns found")
    x = data[gene_cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    y = pd.to_numeric(data["outcome"], errors="raise").to_numpy()
    if len(np.unique(y)) != 2:
        raise ValueError("outcome must contain both classes")

    # sample_id encodes assay plate-well. Keeping plate groups together avoids
    # letting a model learn plate-specific expression shifts from its test set.
    if "sample_id" in data:
        groups = data["sample_id"].astype(str).str.split("-").str[0].to_numpy()
    else:
        # No explicit plate metadata: fall back to standard stratified CV.
        from sklearn.model_selection import StratifiedKFold
        groups = None

    k = min(50, x.shape[1])
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        SelectKBest(score_func=f_classif, k=k),
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced", random_state=0),
    )
    if groups is not None:
        n_groups = len(np.unique(groups))
        if n_groups < 2:
            raise ValueError("At least two assay plates are needed for grouped validation")
        splitter = GroupKFold(n_splits=n_groups)
        folds = splitter.split(x, y, groups)
    else:
        splitter = StratifiedKFold(n_splits=min(5, np.min(np.bincount(y.astype(int)))),
                                   shuffle=True, random_state=0)
        folds = splitter.split(x, y)

    pred = np.full(len(y), np.nan)
    for train, test in folds:
        model.fit(x[train], y[train])
        pred[test] = model.predict_proba(x[test])[:, 1]
    valid = np.isfinite(pred)
    return float(roc_auc_score(y[valid], pred[valid]))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate_auc(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
