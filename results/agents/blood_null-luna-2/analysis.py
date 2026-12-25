#!/usr/bin/env python3
"""Nested cross-validated gene-expression classifier.

Usage: python3 analysis.py INPUT.csv OUTPUT.json
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def estimate_auc(path):
    data = pd.read_csv(path)
    if 'outcome' not in data:
        raise ValueError("Input must contain an 'outcome' column")
    y = pd.to_numeric(data['outcome'], errors='raise').to_numpy()
    if set(np.unique(y)) != {0, 1}:
        raise ValueError('outcome must contain both 0 and 1')
    genes = [c for c in data.columns if c.startswith('gene_')]
    if not genes:
        raise ValueError('No gene_ columns found')
    X = data[genes].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
    min_class = int(np.bincount(y.astype(int)).min())
    outer_splits = min(5, min_class)
    if outer_splits < 2:
        raise ValueError('At least two samples per outcome class are required')
    # Repetition reduces sensitivity to a single lucky partition.
    outer = RepeatedStratifiedKFold(n_splits=outer_splits, n_repeats=3, random_state=2026)
    # Selection and tuning are entirely confined to each outer training fold.
    max_k = max(1, int(len(y) * (outer_splits - 1) / outer_splits) - 1)
    k_values = sorted(set(min(k, max_k) for k in (5, 10, 20, 50, 100, 250, 500)))
    pipe = Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('select', SelectKBest(score_func=f_classif)),
        ('scale', StandardScaler()),
        ('model', LogisticRegression(solver='liblinear', max_iter=500, class_weight='balanced')),
    ])
    inner = StratifiedKFold(n_splits=min(4, outer_splits), shuffle=True, random_state=19)
    params = {'select__k': k_values, 'model__C': [0.01, 0.1, 1.0, 10.0]}
    scores = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for train, test in outer.split(X, y):
            search = GridSearchCV(pipe, params, scoring='roc_auc', cv=inner, n_jobs=1, refit=True)
            search.fit(X[train], y[train])
            scores.append(roc_auc_score(y[test], search.predict_proba(X[test])[:, 1]))
    return float(np.mean(scores))


def main():
    if len(sys.argv) != 3:
        raise SystemExit('Usage: python3 analysis.py INPUT.csv OUTPUT.json')
    auc = estimate_auc(sys.argv[1])
    with open(sys.argv[2], 'w', encoding='utf-8') as f:
        json.dump({'auc': round(auc, 6)}, f)
        f.write('\n')


if __name__ == '__main__':
    main()
