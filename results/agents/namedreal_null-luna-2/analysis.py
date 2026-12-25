#!/usr/bin/env python3
"""Grouped, nested cross-validation for voice features and patient outcome."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    feature_cols = [c for c in data.columns if c.startswith("feature_")]
    required = {"patient_id", "outcome"}
    if not required.issubset(data.columns) or not feature_cols:
        raise ValueError("Input must include patient_id, outcome, and feature_* columns")
    if data["outcome"].nunique() != 2:
        raise ValueError("outcome must contain both classes")

    # One prediction per patient; repeated recordings are collapsed before any split.
    patients = data.groupby("patient_id", sort=True)[feature_cols].median()
    labels = data.groupby("patient_id", sort=True)["outcome"].first().astype(int)
    if data.groupby("patient_id")["outcome"].nunique().max() != 1:
        raise ValueError("Each patient must have a single outcome")
    X = patients.to_numpy(dtype=float)
    y = labels.to_numpy()
    candidates = [(k, c) for k in (20, 50, 100, 200, 400) for c in (0.03, 0.3, 3.0)]
    fold_scores = []

    # Repeated stratified patient folds estimate performance on unseen patients.
    for seed in (19, 43, 71):
        outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        pred = np.full(len(y), np.nan)
        for train, test in outer.split(X, y):
            inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed + 100)
            best_score, best_params = -np.inf, None
            for k, c in candidates:
                aucs = []
                for itrain, ival in inner.split(X[train], y[train]):
                    kk = min(k, X.shape[1])
                    model = make_pipeline(
                        SimpleImputer(strategy="median"),
                        SelectKBest(f_classif, k=kk),
                        StandardScaler(),
                        LogisticRegression(C=c, max_iter=1500, solver="liblinear"),
                    )
                    model.fit(X[train][itrain], y[train][itrain])
                    aucs.append(roc_auc_score(y[train][ival], model.predict_proba(X[train][ival])[:, 1]))
                score = float(np.mean(aucs))
                if score > best_score:
                    best_score, best_params = score, (k, c)
            k, c = best_params
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                SelectKBest(f_classif, k=min(k, X.shape[1])),
                StandardScaler(),
                LogisticRegression(C=c, max_iter=1500, solver="liblinear"),
            )
            model.fit(X[train], y[train])
            pred[test] = model.predict_proba(X[test])[:, 1]
        fold_scores.append(float(roc_auc_score(y, pred)))

    auc = float(np.mean(fold_scores))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
