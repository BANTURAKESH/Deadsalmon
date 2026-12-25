#!/usr/bin/env python3
"""Estimate gene-expression discrimination with patient-level nested cross-validation."""
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def estimate(path):
    df = pd.read_csv(path)
    genes = [c for c in df.columns if c.startswith("gene_")]
    if not genes or "outcome" not in df:
        raise ValueError("Input must contain outcome and gene_* columns")
    # Collapse repeat visits so validation splits always represent new patients.
    if "patient_id" in df:
        df = df.groupby("patient_id", sort=False).agg(
            {**{c: "mean" for c in genes}, "outcome": "first"}
        ).reset_index(drop=True)
    X = df[genes].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(df["outcome"], errors="raise").to_numpy(dtype=int)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("outcome must contain both 0 and 1")
    counts = np.bincount(y)
    folds = min(5, int(counts.min()))
    if folds < 2:
        raise ValueError("Each outcome class needs at least two patients")
    k_values = [k for k in (10, 25, 50, 100, 250, "all") if k == "all" or k <= X.shape[1]]
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("select", SelectKBest(score_func=f_classif)),
        ("model", LogisticRegression(solver="liblinear", class_weight="balanced", max_iter=2000, random_state=17)),
    ])
    grid = {"select__k": k_values, "model__C": [0.01, 0.1, 1.0, 10.0]}
    outer = RepeatedStratifiedKFold(n_splits=folds, n_repeats=5, random_state=2026)
    scores = []
    for train, test in outer.split(X, y):
        inner_n = min(3, int(np.bincount(y[train]).min()))
        inner = StratifiedKFold(n_splits=inner_n, shuffle=True, random_state=19)
        search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner, n_jobs=1, refit=True)
        search.fit(X[train], y[train])
        scores.append(roc_auc_score(y[test], search.predict_proba(X[test])[:, 1]))
    return float(np.mean(scores))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_csv")
    parser.add_argument("output_json")
    args = parser.parse_args()
    auc = estimate(args.input_csv)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump({"auc": round(auc, 4)}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
