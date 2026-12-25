#!/usr/bin/env python3
"""Estimate patient-level diagnostic AUC from gene expression."""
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


def make_model(k, c, n_features):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        SelectKBest(score_func=f_classif, k=min(k, n_features)),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=2000, solver="liblinear", random_state=0),
    )


def patient_auc(y, score, groups):
    frame = pd.DataFrame({"y": y, "score": score, "group": groups})
    patients = frame.groupby("group", sort=False).agg(y=("y", "first"), score=("score", "mean"))
    return roc_auc_score(patients.y, patients.score)


def estimate_auc(path):
    data = pd.read_csv(path)
    required = {"patient_id", "outcome"}
    if not required.issubset(data.columns):
        raise ValueError("Input must contain patient_id and outcome columns")
    genes = [c for c in data.columns if c.startswith("gene_")]
    if not genes:
        raise ValueError("No gene_* expression columns found")
    x = data[genes].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(data.outcome, errors="raise").to_numpy()
    groups = data.patient_id.astype(str).to_numpy()
    if len(np.unique(y)) != 2 or len(np.unique(groups)) < 8:
        raise ValueError("Need two outcome classes and at least eight distinct patients")
    patient_outcomes = pd.DataFrame({"group": groups, "y": y}).groupby("group").y.nunique()
    if (patient_outcomes != 1).any():
        raise ValueError("Each patient_id must have a single outcome")

    # Nested group-stratified CV keeps each patient entirely out of its test fold.
    outer_splits, inner_splits = 5, 3
    ks = (10, 25, 50, 100, 250, 500, 1000, 2000)
    cs = (0.01, 0.1, 1.0)
    repeat_aucs = []
    for repeat in range(3):
        outer = StratifiedGroupKFold(n_splits=outer_splits, shuffle=True, random_state=731 + repeat)
        oof = np.full(len(y), np.nan)
        for train, test in outer.split(x, y, groups):
            inner = StratifiedGroupKFold(n_splits=inner_splits, shuffle=True, random_state=1901 + repeat)
            folds = list(inner.split(x[train], y[train], groups[train]))
            best_params, best_score = None, -np.inf
            for k in ks:
                for c in cs:
                    scores = np.full(len(train), np.nan)
                    for itr, iva in folds:
                        model = make_model(k, c, x.shape[1])
                        model.fit(x[train][itr], y[train][itr])
                        scores[iva] = model.predict_proba(x[train][iva])[:, 1]
                    auc = patient_auc(y[train], scores, groups[train])
                    if auc > best_score:
                        best_score, best_params = auc, (k, c)
            model = make_model(*best_params, x.shape[1])
            model.fit(x[train], y[train])
            oof[test] = model.predict_proba(x[test])[:, 1]
        if np.isnan(oof).any():
            raise RuntimeError("Cross-validation failed to produce all predictions")
        repeat_aucs.append(patient_auc(y, oof, groups))
    return float(np.mean(repeat_aucs))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate_auc(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as out:
        json.dump({"auc": auc}, out)
        out.write("\n")


if __name__ == "__main__":
    main()
