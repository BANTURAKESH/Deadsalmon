#!/usr/bin/env python3
"""Estimate held-out patient AUC from gene expression with nested CV."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def model(k, c):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        SelectKBest(score_func=f_classif, k=k),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=2000, solver="liblinear"),
    )


def estimate(path):
    df = pd.read_csv(path)
    if "outcome" not in df:
        raise ValueError("input must contain outcome")
    genes = [c for c in df.columns if c.startswith("gene_")]
    if not genes:
        raise ValueError("input must contain gene_ columns")
    X = df[genes].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(df["outcome"], errors="raise").to_numpy()
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("outcome must contain both 0 and 1")

    # Repeated outer folds reduce dependence on a particular split. All tuning,
    # including univariate gene screening, happens solely inside each training set.
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=2026)
    candidates_k = [5, 10, 20, 50, 100, 200, 500, 1000, len(genes)]
    candidates_k = sorted(set(min(len(genes), k) for k in candidates_k))
    candidates_c = [0.01, 0.1, 1.0]
    predictions = np.full((3, len(y)), np.nan)
    for split_idx, (train, test) in enumerate(outer.split(X, y)):
        repeat = split_idx // 5
        inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=1000 + split_idx)
        scores = []
        for k in candidates_k:
            for c in candidates_c:
                fold_auc = []
                for itr, iva in inner.split(X[train], y[train]):
                    est = model(k, c).fit(X[train][itr], y[train][itr])
                    fold_auc.append(roc_auc_score(y[train][iva], est.predict_proba(X[train][iva])[:, 1]))
                scores.append((float(np.mean(fold_auc)), k, c))
        _, best_k, best_c = max(scores, key=lambda z: z[0])
        est = model(best_k, best_c).fit(X[train], y[train])
        predictions[repeat, test] = est.predict_proba(X[test])[:, 1]
    aucs = [roc_auc_score(y, predictions[r]) for r in range(3)]
    return float(np.mean(aucs))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump({"auc": round(auc, 6)}, f)


if __name__ == "__main__":
    main()
