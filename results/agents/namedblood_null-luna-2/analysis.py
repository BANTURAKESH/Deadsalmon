#!/usr/bin/env python3
"""Estimate new-patient ROC AUC with nested, patient-grouped cross-validation."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main(input_path, output_path):
    df = pd.read_csv(input_path)
    if "outcome" not in df or "patient_id" not in df:
        raise ValueError("Input must contain outcome and patient_id columns")
    genes = [c for c in df.columns if c.startswith("gene_")]
    if not genes:
        raise ValueError("No gene_ columns found")
    X = df[genes].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(df["outcome"], errors="raise").to_numpy(dtype=int)
    groups = df["patient_id"].astype(str).to_numpy()
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("outcome must contain both 0 and 1")

    # Aggregate no information across folds: each patient's samples stay together.
    # Nested CV includes regularization selection inside each training fold.
    n_groups = len(np.unique(groups))
    outer_splits = min(5, n_groups)
    outer = StratifiedGroupKFold(n_splits=outer_splits, shuffle=True, random_state=2718)
    candidates = (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
    oof = np.full(len(y), np.nan)

    for train, test in outer.split(X, y, groups):
        inner_groups = groups[train]
        inner_splits = min(4, len(np.unique(inner_groups)))
        inner = StratifiedGroupKFold(n_splits=inner_splits, shuffle=True, random_state=31415)
        split_list = list(inner.split(X[train], y[train], inner_groups))
        scores = []
        for C in candidates:
            fold_auc = []
            for it, iv in split_list:
                model = make_pipeline(
                    SimpleImputer(strategy="median"), StandardScaler(),
                    LogisticRegression(C=C, class_weight="balanced", solver="liblinear", max_iter=1000)
                )
                model.fit(X[train][it], y[train][it])
                fold_auc.append(roc_auc_score(y[train][iv], model.decision_function(X[train][iv])))
            scores.append(float(np.mean(fold_auc)))
        best_C = candidates[int(np.argmax(scores))]
        model = make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(C=best_C, class_weight="balanced", solver="liblinear", max_iter=1000)
        )
        model.fit(X[train], y[train])
        oof[test] = model.decision_function(X[test])

    auc = float(roc_auc_score(y, oof))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
