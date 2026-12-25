#!/usr/bin/env python3
"""Leakage-controlled repeated cross-validation AUC for gene expression."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main(input_path, output_path):
    frame = pd.read_csv(input_path)
    if 'outcome' not in frame.columns:
        raise ValueError("Input CSV must contain an 'outcome' column")
    gene_cols = [c for c in frame.columns if c.startswith('gene_')]
    if not gene_cols:
        raise ValueError("Input CSV must contain gene_* columns")
    X = frame[gene_cols].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
    y = pd.to_numeric(frame['outcome'], errors='raise').to_numpy()
    if len(np.unique(y)) != 2 or not np.isin(y, [0, 1]).all():
        raise ValueError("outcome must contain both binary labels 0 and 1")

    # Each transform is fitted on each training fold. Fixed ridge logistic
    # regression suits p >> n and avoids selecting a model on evaluation folds.
    model = make_pipeline(
        SimpleImputer(strategy='median'),
        StandardScaler(),
        LogisticRegression(C=0.01, solver='lbfgs', max_iter=2000),
    )
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=2026)
    predictions = np.zeros((len(y), 5), dtype=float)
    for fold, (train, test) in enumerate(cv.split(X, y)):
        model.fit(X[train], y[train])
        predictions[test, fold // 5] = model.decision_function(X[test])
    auc = float(roc_auc_score(y, predictions.mean(axis=1)))
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump({'auc': auc}, f)
        f.write('\n')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('Usage: python3 analysis.py INPUT.csv OUTPUT.json')
    main(sys.argv[1], sys.argv[2])
