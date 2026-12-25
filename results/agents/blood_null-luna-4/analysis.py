#!/usr/bin/env python3
"""Nested cross-validation AUC estimate for gene-expression classification.

Usage: python3 analysis.py INPUT.csv OUTPUT.json
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main(input_path, output_path):
    df = pd.read_csv(input_path)
    if "outcome" not in df:
        raise ValueError("Input CSV must contain an 'outcome' column")
    y = pd.to_numeric(df["outcome"], errors="raise").to_numpy()
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("outcome must contain both 0 and 1")
    # Exclude identifiers and the target; use numeric expression columns only.
    candidates = df.drop(columns=["outcome", "sample_id"], errors="ignore")
    X = candidates.select_dtypes(include=[np.number]).to_numpy(dtype=float)
    if X.shape[1] == 0:
        raise ValueError("No numeric gene columns found")

    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("select", SelectKBest(score_func=f_classif)),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(solver="liblinear", max_iter=1000, class_weight="balanced")),
    ])
    # All feature selection and tuning happen inside each training fold.
    ks = sorted(set(min(k, X.shape[1]) for k in (5, 10, 20, 50, 100, 250, 500)))
    params = {"select__k": ks, "model__C": [0.01, 0.1, 1.0]}
    n_repeats = 3
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_repeats, random_state=271828)
    patient_prob = np.zeros((n_repeats, len(y)), dtype=float)
    repeat_auc = []
    for split_no, (train, test) in enumerate(outer.split(X, y)):
        repeat_no = split_no // 5
        inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=1000 + split_no)
        search = GridSearchCV(pipe, params, scoring="roc_auc", cv=inner, n_jobs=1, refit=True)
        search.fit(X[train], y[train])
        prob = search.predict_proba(X[test])[:, 1]
        patient_prob[repeat_no, test] = prob
    repeat_auc = [roc_auc_score(y, patient_prob[r]) for r in range(n_repeats)]

    # Patient-stratified bootstrap of the mean repeated-CV predictions.
    avg_prob = patient_prob.mean(axis=0)
    auc = float(roc_auc_score(y, avg_prob))
    rng = np.random.default_rng(314159)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    boot = np.empty(2000)
    for b in range(len(boot)):
        ix = np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])
        boot[b] = roc_auc_score(y[ix], avg_prob[ix])
    lo, hi = np.quantile(boot, [0.025, 0.975])
    # Require evidence above chance for a positive call; reserve "no" for a
    # tightly bounded near-chance result. Other cases remain inconclusive.
    if lo > 0.5:
        signal = "yes"
    elif hi < 0.60:
        signal = "no"
    else:
        signal = "inconclusive"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"auc": round(auc, 6)}, f)
        f.write("\n")
    print(json.dumps({"auc": auc, "bootstrap_95": [float(lo), float(hi)], "repeat_auc": repeat_auc, "signal": signal}))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
