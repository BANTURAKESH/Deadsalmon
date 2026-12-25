#!/usr/bin/env python3
"""Estimate progression AUC with plate-held-out validation.

Usage: python3 analysis.py INPUT.csv OUTPUT.json
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    gene_cols = [c for c in data.columns if c.startswith("gene_")]
    if "outcome" not in data or not gene_cols:
        raise ValueError("Input must contain outcome and gene_* columns")
    X = data[gene_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(data["outcome"], errors="raise").to_numpy(dtype=int)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("outcome must contain both 0 and 1")

    # sample_id encodes assay plate. Hold out whole plates to estimate transfer
    # to patients assayed on a plate absent from training. Identifiers never enter X.
    groups = None
    if "sample_id" in data:
        candidate = data["sample_id"].astype(str).str.split("-", n=1).str[0].to_numpy()
        if len(np.unique(candidate)) > 1:
            groups = candidate
    if groups is None:
        splits = StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X, y)
    else:
        splits = LeaveOneGroupOut().split(X, y, groups)

    scores = np.full(len(y), np.nan)
    for train, test in splits:
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=0.01, solver="liblinear", max_iter=2000),
        )
        model.fit(X[train], y[train])
        scores[test] = model.decision_function(X[test])
    if not np.isfinite(scores).all():
        raise RuntimeError("Some rows did not receive out-of-fold predictions")
    auc = float(roc_auc_score(y, scores))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
