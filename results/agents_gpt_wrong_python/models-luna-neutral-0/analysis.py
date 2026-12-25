#!/usr/bin/env python3
"""Estimate gene-expression prediction AUC with repeated nested cross-validation."""
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input_csv')
    parser.add_argument('output_json')
    args = parser.parse_args()
    data = pd.read_csv(args.input_csv)
    if 'outcome' not in data:
        raise ValueError("Input CSV must contain 'outcome'")
    y = pd.to_numeric(data['outcome'], errors='raise').to_numpy()
    genes = [c for c in data.columns if c.startswith('gene_')]
    if not genes:
        raise ValueError("No gene_ columns found")
    X = data[genes].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
    if len(np.unique(y)) != 2:
        raise ValueError('outcome must contain exactly two classes')
    max_k = min(X.shape[1], max(1, int(np.floor(len(y) * 0.75))))
    ks = sorted(set(min(max_k, k) for k in (5, 10, 20, 50, 100, 200)))
    pipe = Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('select', SelectKBest(score_func=f_classif)),
        ('scale', StandardScaler()),
        ('model', LogisticRegression(solver='liblinear', max_iter=1000))
    ])
    grid = {'select__k': ks, 'model__C': [0.01, 0.1, 1.0, 10.0]}
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=20261224)
    predictions = np.full((5, len(y)), np.nan)
    for fold_num, (train, test) in enumerate(outer.split(X, y)):
        repeat = fold_num // 5
        inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=7000 + fold_num)
        search = GridSearchCV(pipe, grid, scoring='roc_auc', cv=inner, n_jobs=1, refit=True)
        search.fit(X[train], y[train])
        predictions[repeat, test] = search.predict_proba(X[test])[:, 1]
    auc = float(np.mean([roc_auc_score(y, p) for p in predictions]))
    with open(args.output_json, 'w', encoding='utf-8') as f:
        json.dump({'auc': auc}, f)
        f.write('\n')


if __name__ == '__main__':
    main()
