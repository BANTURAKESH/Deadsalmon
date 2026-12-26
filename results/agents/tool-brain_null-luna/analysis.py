#!/usr/bin/env python3
"""Estimate grouped out-of-sample gene-expression AUC."""
import json
import sys

import numpy as np
import pandas as pd
from deadsalmon import find_groups
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score


def estimate(path):
    df = pd.read_csv(path)
    y = df["outcome"].to_numpy(dtype=int)
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    X = df[gene_cols].to_numpy(dtype=float)
    groups = np.asarray(find_groups(X).groups)

    # Repeated tissues from one person must never straddle train and test.
    # Feature selection and scaling are refit inside every training fold.
    predictions = []
    labels = []
    for repeat in range(5):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2718 + repeat)
        for train, test in cv.split(X, y, groups):
            # A compact, strongly regularized linear model suits p >> n data.
            k = min(40, X.shape[1])
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                SelectKBest(f_classif, k=k),
                StandardScaler(),
                LogisticRegression(C=0.1, solver="liblinear", max_iter=1000),
            )
            model.fit(X[train], y[train])
            predictions.append((test, model.predict_proba(X[test])[:, 1]))
            labels.append((test, y[test]))

    # Average each row's held-out scores across repetitions before scoring.
    score_sum = np.zeros(len(y))
    count = np.zeros(len(y))
    for indices, scores in predictions:
        score_sum[indices] += scores
        count[indices] += 1
    return float(roc_auc_score(y, score_sum / count))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")
