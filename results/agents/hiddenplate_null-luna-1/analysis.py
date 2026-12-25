#!/usr/bin/env python3
"""Estimate out-of-sample ROC AUC from gene expression using nested CV."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def estimate_auc(path):
    data = pd.read_csv(path)
    if "outcome" not in data:
        raise ValueError("Input must contain an outcome column")
    gene_cols = [c for c in data.columns if c.startswith("gene_")]
    if not gene_cols:
        raise ValueError("Input must contain gene_ columns")
    X = data[gene_cols].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(data["outcome"], errors="coerce")
    good = y.notna()
    X, y = X.loc[good], y.loc[good].astype(int)
    if y.nunique() != 2 or y.value_counts().min() < 5:
        raise ValueError("outcome must contain at least five examples of each of two classes")
    # Impute within each training fold. Feature selection is also part of the pipeline.
    from sklearn.impute import SimpleImputer
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("select", SelectKBest(score_func=f_classif)),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(C=1.0, max_iter=2000, solver="liblinear")),
    ])
    ks = sorted(set(min(k, X.shape[1]) for k in (1, 2, 3, 5, 8, 10, 20)))
    inner = StratifiedKFold(n_splits=min(4, int(y.value_counts().min())), shuffle=True, random_state=1301)
    search = GridSearchCV(pipe, {"select__k": ks}, scoring="roc_auc", cv=inner, n_jobs=1, refit=True)
    outer = RepeatedStratifiedKFold(n_splits=min(5, int(y.value_counts().min())), n_repeats=5, random_state=42)
    fold_aucs = []
    for train, test in outer.split(X, y):
        search.fit(X.iloc[train], y.iloc[train])
        score = search.predict_proba(X.iloc[test])[:, 1]
        fold_aucs.append(roc_auc_score(y.iloc[test], score))
    return float(np.mean(fold_aucs))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate_auc(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
