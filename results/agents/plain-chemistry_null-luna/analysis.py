#!/usr/bin/env python3
"""Estimate out-of-sample AUC for the outcome from chemistry features."""
import json
import sys
import warnings
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main(input_path, output_path):
    df = pd.read_csv(input_path)
    if 'outcome' not in df:
        raise ValueError("input must contain an 'outcome' column")
    y = pd.to_numeric(df['outcome'], errors='raise').to_numpy()
    if not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2:
        raise ValueError('outcome must contain both 0 and 1')
    cols = [c for c in df.columns if c not in ('outcome', 'sample_id')]
    if not cols:
        raise ValueError('no feature columns found')
    X = df[cols].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float, copy=True)
    X[~np.isfinite(X)] = np.nan
    n, p = X.shape
    min_class = int(np.bincount(y.astype(int)).min())
    folds = min(5, min_class)
    if folds < 2:
        raise ValueError('need at least two examples in each outcome class')

    # Ranking and tuning occur only within each training split.
    cap = max(1, int((n * (folds - 1) / folds) // 3))
    ks = sorted(set(min(k, p, cap) for k in (1, 3, 5, 10, 20, 40)))
    Cs = (0.03, 0.3, 3.0)
    repeats = 5
    pred_sum = np.zeros(n)
    pred_count = np.zeros(n)

    for seed in range(1701, 1701 + repeats):
        outer = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        for train_idx, test_idx in outer.split(X, y):
            Xa, ya = X[train_idx], y[train_idx]
            inner_folds = min(4, int(np.bincount(ya.astype(int)).min()))
            inner = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=seed + 991)
            scores = {}
            for k in ks:
                for C in Cs:
                    vals = []
                    for it, iv in inner.split(Xa, ya):
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore')
                            fvals = f_classif(Xa[it], ya[it])[0]
                        fvals = np.nan_to_num(fvals, nan=-np.inf, posinf=-np.inf)
                        chosen = np.argsort(fvals)[-k:]
                        model = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                                              LogisticRegression(C=C, max_iter=300, solver='liblinear'))
                        model.fit(Xa[it][:, chosen], ya[it])
                        vals.append(roc_auc_score(ya[iv], model.predict_proba(Xa[iv][:, chosen])[:, 1]))
                    scores[(k, C)] = float(np.mean(vals))
            best_k, best_C = max(scores, key=scores.get)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                fvals = f_classif(Xa, ya)[0]
            chosen = np.argsort(np.nan_to_num(fvals, nan=-np.inf, posinf=-np.inf))[-best_k:]
            model = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                                  LogisticRegression(C=best_C, max_iter=300, solver='liblinear'))
            model.fit(Xa[:, chosen], ya)
            prob = model.predict_proba(X[test_idx][:, chosen])[:, 1]
            pred_sum[test_idx] += prob
            pred_count[test_idx] += 1

    auc = float(roc_auc_score(y, pred_sum / pred_count))
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump({'auc': auc}, f)
        f.write('\n')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('usage: python3 analysis.py INPUT.csv OUTPUT.json')
    main(sys.argv[1], sys.argv[2])
