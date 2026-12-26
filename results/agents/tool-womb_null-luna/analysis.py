#!/usr/bin/env python3
"""Grouped cross-validated gene-expression classifier; writes an AUC JSON result."""
import json
import sys

import numpy as np
import pandas as pd
from deadsalmon import find_groups
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def model(k, c, seed):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        SelectKBest(score_func=f_classif, k=k),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=1500, solver="liblinear", random_state=seed),
    )


def estimate_auc(path):
    df = pd.read_csv(path)
    if "outcome" not in df:
        raise ValueError("input must contain outcome")
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    if not gene_cols:
        raise ValueError("input must contain gene_ columns")
    X = df[gene_cols].replace([np.inf, -np.inf], np.nan)
    y = df["outcome"].to_numpy()
    groups = find_groups(X).groups

    # Every preprocessing and feature-selection step is fitted inside each fold.
    # Grouped outer folds estimate performance on patients absent from training.
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2718)
    predictions = np.full(len(y), np.nan)
    for fold, (train, test) in enumerate(outer.split(X, y, groups)):
        inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=811 + fold)
        max_k = min(X.shape[1], len(train) - 2)
        ks = sorted(set(min(k, max_k) for k in (50, 200, X.shape[1])))
        candidates = [(k, c) for k in ks for c in (0.03, 0.3, 3.0)]
        scores = []
        for k, c in candidates:
            fold_scores = []
            for itrain, ival in inner.split(X.iloc[train], y[train], groups[train]):
                tr, va = train[itrain], train[ival]
                if np.unique(y[tr]).size < 2 or np.unique(y[va]).size < 2:
                    continue
                fitted = model(k, c, 1000 + fold).fit(X.iloc[tr], y[tr])
                fold_scores.append(roc_auc_score(y[va], fitted.predict_proba(X.iloc[va])[:, 1]))
            scores.append(np.mean(fold_scores) if fold_scores else 0.5)
        best_k, best_c = candidates[int(np.argmax(scores))]
        fitted = model(best_k, best_c, 2000 + fold).fit(X.iloc[train], y[train])
        predictions[test] = fitted.predict_proba(X.iloc[test])[:, 1]
    if np.isnan(predictions).any():
        raise RuntimeError("some rows did not receive an out-of-fold prediction")
    # A patient contributes one score, so patients with more sampled cells do
    # not dominate the reported AUC. Inferred groups with occasional label
    # disagreement use the majority label.
    patient_scores = []
    patient_labels = []
    for group in np.unique(groups):
        rows = np.flatnonzero(groups == group)
        patient_scores.append(float(np.mean(predictions[rows])))
        patient_labels.append(int(np.mean(y[rows]) >= 0.5))
    return float(roc_auc_score(patient_labels, patient_scores))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate_auc(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
