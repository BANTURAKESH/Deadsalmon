#!/usr/bin/env python3
"""Estimate out-of-sample gene-expression AUC with repeated nested CV."""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def estimate_auc(path):
    df = pd.read_csv(path)
    if 'outcome' not in df.columns:
        raise ValueError("input must contain an 'outcome' column")
    y = pd.to_numeric(df['outcome'], errors='raise').to_numpy()
    if not set(np.unique(y)).issubset({0, 1}) or len(np.unique(y)) != 2:
        raise ValueError("outcome must contain both 0 and 1")
    genes = [c for c in df.columns if c not in ('outcome', 'sample_id')]
    if not genes:
        raise ValueError('no gene columns found')
    X = df[genes].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
    # Every learned preprocessing step is fit only on the training fold.
    pipe = Pipeline([
        ('impute', SimpleImputer(strategy='mean')),
        ('select', SelectKBest(score_func=f_classif)),
        ('scale', StandardScaler()),
        ('model', LogisticRegression(solver='liblinear', max_iter=2000)),
    ])
    ks = [k for k in (25, 100, 500, 'all') if k == 'all' or k <= X.shape[1]]
    grid = {'select__k': ks, 'model__C': [0.01, 0.1, 1, 10]}
    repeat_scores = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for repeat in range(3):
            truth, pred = [], []
            splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=8100 + repeat)
            for train, test in splitter.split(X, y):
                inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=9200 + repeat)
                search = GridSearchCV(pipe, grid, scoring='roc_auc', cv=inner, n_jobs=1, refit=True)
                search.fit(X[train], y[train])
                pred.extend(search.predict_proba(X[test])[:, 1])
                truth.extend(y[test])
            repeat_scores.append(roc_auc_score(truth, pred))
    return float(np.mean(repeat_scores))


def main():
    if len(sys.argv) != 3:
        raise SystemExit('usage: python3 analysis.py INPUT.csv OUTPUT.json')
    auc = estimate_auc(sys.argv[1])
    with open(sys.argv[2], 'w', encoding='utf-8') as f:
        json.dump({'auc': auc}, f, indent=2)
        f.write('\n')


if __name__ == '__main__':
    main()
