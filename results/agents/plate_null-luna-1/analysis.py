#!/usr/bin/env python3
"""Estimate out-of-sample gene-expression AUC using repeated nested CV.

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


def main(input_path, output_path):
    df = pd.read_csv(input_path)
    if 'outcome' not in df:
        raise ValueError("Input must contain an 'outcome' column")
    gene_cols = [c for c in df.columns if c.startswith('gene_')]
    if not gene_cols:
        raise ValueError("Input must contain gene_ expression columns")
    valid = df['outcome'].notna()
    X = df.loc[valid, gene_cols].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
    y = pd.to_numeric(df.loc[valid, 'outcome'], errors='raise').to_numpy()
    labels = np.unique(y)
    if len(labels) != 2:
        raise ValueError('outcome must contain exactly two classes')
    if not np.array_equal(labels, [0, 1]):
        y = (y == labels[-1]).astype(int)
    n, p = X.shape
    min_class = int(np.bincount(y).min())
    outer_splits = min(5, min_class)
    if outer_splits < 2:
        raise ValueError('Need at least two observations in each outcome class')
    repeats = 3 if n >= 80 else 5
    k_choices = sorted(set(min(k, p) for k in (10, 25, 50, 100, 250, 500, p)))
    pipe = Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('scale', StandardScaler()),
        ('select', SelectKBest(score_func=f_classif)),
        ('model', LogisticRegression(solver='liblinear', max_iter=1500, class_weight='balanced')),
    ])
    grid = {'select__k': k_choices, 'model__C': [0.003, 0.03, 0.3, 3.0, 30.0]}
    outer = RepeatedStratifiedKFold(n_splits=outer_splits, n_repeats=repeats, random_state=271828)
    preds = np.full((repeats, n), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for fold, (train, test) in enumerate(outer.split(X, y)):
            repeat = fold // outer_splits
            inner_n = min(4, int(np.bincount(y[train]).min()))
            inner = StratifiedKFold(n_splits=inner_n, shuffle=True, random_state=1000 + fold)
            search = GridSearchCV(pipe, grid, scoring='roc_auc', cv=inner, n_jobs=1, refit=True)
            search.fit(X[train], y[train])
            preds[repeat, test] = search.predict_proba(X[test])[:, 1]
    aucs = [roc_auc_score(y, preds[r]) for r in range(repeats)]
    auc = float(np.mean(aucs))
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump({'auc': round(auc, 6)}, f)
        f.write('\n')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('Usage: python3 analysis.py INPUT.csv OUTPUT.json')
    main(sys.argv[1], sys.argv[2])
