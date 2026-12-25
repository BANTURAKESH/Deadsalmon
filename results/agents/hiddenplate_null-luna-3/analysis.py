#!/usr/bin/env python3
"""Estimate gene-expression prediction AUC with nested cross-validation."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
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
    data = pd.read_csv(path)
    genes = [col for col in data.columns if col.startswith("gene_")]
    if "outcome" not in data or not genes:
        raise ValueError("Input must contain outcome and gene_* columns")
    X = data[genes].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    y = data["outcome"].to_numpy()
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("outcome must contain both 0 and 1")

    # Inner CV selects feature count and regularization using training patients only.
    ks = sorted(set(min(k, X.shape[1]) for k in (5, 10, 20, 40, 80, 160, 320)))
    cs = (0.03, 0.1, 0.3, 1.0)
    outer_scores = []
    for seed in range(5):
        outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=410 + seed)
        scores = np.empty(len(y), dtype=float)
        for train, test in outer.split(X, y):
            inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=900 + seed)
            best_auc, best_params = -np.inf, (20, 0.1)
            for k in ks:
                for c in cs:
                    fold_aucs = []
                    for itr, iva in inner.split(X[train], y[train]):
                        fitted = model(k, c).fit(X[train][itr], y[train][itr])
                        fold_aucs.append(roc_auc_score(y[train][iva], fitted.decision_function(X[train][iva])))
                    value = float(np.mean(fold_aucs))
                    if value > best_auc:
                        best_auc, best_params = value, (k, c)
            fitted = model(*best_params).fit(X[train], y[train])
            scores[test] = fitted.decision_function(X[test])
        outer_scores.append(roc_auc_score(y, scores))
    return float(np.mean(outer_scores))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as out:
        json.dump({"auc": auc}, out)
        out.write("\n")


if __name__ == "__main__":
    main()
