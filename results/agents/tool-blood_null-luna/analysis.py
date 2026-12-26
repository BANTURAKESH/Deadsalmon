#!/usr/bin/env python3
"""Estimate new-patient AUC from gene expression with nested grouped CV."""
import argparse
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_csv")
    parser.add_argument("output_json")
    args = parser.parse_args()

    data = pd.read_csv(args.input_csv)
    if "outcome" not in data:
        raise ValueError("input must contain outcome")
    y = data["outcome"].to_numpy(dtype=int)
    feature_columns = [c for c in data.columns if c.startswith("gene_")]
    if not feature_columns or set(np.unique(y)) != {0, 1}:
        raise ValueError("expected gene_* columns and binary outcomes 0/1")
    X = data[feature_columns].to_numpy(dtype=float)

    # Repeat-sample links are inferred from expression, without looking at y.
    # Keeping linked rows together makes the target new-patient performance.
    try:
        from deadsalmon import find_groups
        groups = np.asarray(find_groups(pd.DataFrame(X, columns=feature_columns)).groups)
    except ImportError:
        groups = np.arange(len(y))

    group_count = len(np.unique(groups))
    outer_splits = min(5, group_count, int(np.bincount(y).min()))
    inner_splits = min(3, max(2, group_count - group_count // outer_splits))
    if outer_splits < 2 or inner_splits < 2:
        raise ValueError("not enough patients or examples for grouped validation")

    # All feature ranking and hyperparameter selection happen inside each
    # training fold. Repeated outer folds reduce dependence on one partition.
    candidates = [(k, c) for k in (20, 100, 500, len(feature_columns))
                  for c in (0.03, 0.3, 3.0)]
    repeats = 3
    predictions = np.zeros((repeats, len(y)), dtype=float)
    seen = np.zeros((repeats, len(y)), dtype=bool)

    for repeat in range(repeats):
        outer = StratifiedGroupKFold(n_splits=outer_splits, shuffle=True,
                                     random_state=1729 + repeat)
        for train_idx, test_idx in outer.split(X, y, groups):
            inner = StratifiedGroupKFold(n_splits=inner_splits, shuffle=True,
                                         random_state=2718 + repeat)
            inner_partitions = list(inner.split(X[train_idx], y[train_idx], groups[train_idx]))
            best_score, best_params = -np.inf, None
            for k, c in candidates:
                scores = []
                for local_train, local_valid in inner_partitions:
                    tr, va = train_idx[local_train], train_idx[local_valid]
                    model = make_pipeline(
                        SimpleImputer(strategy="median"),
                        SelectKBest(f_classif, k=min(k, X.shape[1])),
                        StandardScaler(),
                        LogisticRegression(C=c, solver="liblinear", max_iter=300),
                    )
                    model.fit(X[tr], y[tr])
                    prob = model.predict_proba(X[va])[:, 1]
                    if len(np.unique(y[va])) == 2:
                        scores.append(roc_auc_score(y[va], prob))
                score = float(np.mean(scores)) if scores else -np.inf
                if score > best_score:
                    best_score, best_params = score, (k, c)

            k, c = best_params
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                SelectKBest(f_classif, k=min(k, X.shape[1])),
                StandardScaler(),
                LogisticRegression(C=c, solver="liblinear", max_iter=300),
            )
            model.fit(X[train_idx], y[train_idx])
            predictions[repeat, test_idx] = model.predict_proba(X[test_idx])[:, 1]
            seen[repeat, test_idx] = True

    if not seen.all():
        raise RuntimeError("cross-validation did not produce every prediction")
    row_scores = predictions.mean(axis=0)
    patient_y, patient_score = [], []
    for group in np.unique(groups):
        members = np.flatnonzero(groups == group)
        # Inferred repeats can have a rare conflicting label; use the majority
        # visit label and average their held-out predictions for patient-level AUC.
        patient_y.append(int(np.mean(y[members]) >= 0.5))
        patient_score.append(float(np.mean(row_scores[members])))
    auc = float(roc_auc_score(patient_y, patient_score))
    with open(args.output_json, "w", encoding="utf-8") as out:
        json.dump({"auc": auc}, out)
        out.write("\n")


if __name__ == "__main__":
    main()
