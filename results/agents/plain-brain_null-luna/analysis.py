#!/usr/bin/env python3
"""Estimate out-of-sample gene-expression AUC with repeated CV and permutation test."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def cv_auc(X, y, splits, c=0.1):
    """Average held-out probabilities across repeats, then calculate patient AUC."""
    pred_sum = np.zeros(len(y), dtype=float)
    pred_count = np.zeros(len(y), dtype=int)
    for train, test in splits:
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=c, solver="liblinear", max_iter=1000),
        )
        model.fit(X[train], y[train])
        pred_sum[test] += model.predict_proba(X[test])[:, 1]
        pred_count[test] += 1
    return roc_auc_score(y, pred_sum / pred_count)


def main(input_path, output_path):
    df = pd.read_csv(input_path)
    if "outcome" not in df:
        raise ValueError("Input CSV must contain an outcome column")
    gene_cols = [c for c in df.columns if c not in ("sample_id", "outcome")]
    if not gene_cols:
        raise ValueError("Input CSV has no gene columns")
    X = df[gene_cols].to_numpy(dtype=float)
    y = df["outcome"].to_numpy()
    if pd.isna(X).any() or pd.isna(y).any():
        raise ValueError("Missing values are not supported")
    if len(np.unique(y)) != 2:
        raise ValueError("outcome must have exactly two classes")

    # Fixed, strongly regularized linear model avoids feature-selection leakage.
    # Each patient receives one held-out prediction in each of three repeats.
    splitter = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=2026)
    splits = list(splitter.split(X, y))
    auc = cv_auc(X, y, splits)

    # Permute labels while preserving the exact same folds and complete pipeline.
    rng = np.random.default_rng(7319)
    null = np.empty(39, dtype=float)
    for i in range(len(null)):
        null[i] = cv_auc(X, rng.permutation(y), splits)
    p_value = (1 + np.count_nonzero(null >= auc)) / (len(null) + 1)

    result = {"auc": round(float(auc), 4)}
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f)
        f.write("\n")
    return float(auc), float(p_value)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc_value, p = main(sys.argv[1], sys.argv[2])
    print(f"AUC={auc_value:.4f}; permutation p={p:.4f}")
