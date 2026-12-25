#!/usr/bin/env python3
"""Plate-held-out gene expression AUC for binary progression."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def estimate_auc(path):
    df = pd.read_csv(path)
    if "outcome" not in df or "sample_id" not in df:
        raise ValueError("CSV must contain outcome and sample_id columns")
    genes = [c for c in df.columns if c.startswith("gene_")]
    if not genes:
        raise ValueError("No gene_* columns found")
    y = pd.to_numeric(df.outcome, errors="raise").to_numpy()
    # Plate is encoded by sample_id. Holding out an entire plate tests whether
    # expression signal transfers to patients assayed on an unseen plate.
    groups = df.sample_id.astype(str).str.split("-").str[0].to_numpy()
    X = df[genes].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if len(np.unique(y)) != 2:
        raise ValueError("outcome must contain both binary classes")
    pred = np.full(len(y), np.nan)
    splitter = LeaveOneGroupOut()
    for train, test in splitter.split(X, y, groups):
        k = min(25, X.shape[1])
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            SelectKBest(score_func=f_classif, k=k),
            StandardScaler(),
            LogisticRegression(C=0.1, class_weight="balanced", solver="liblinear", max_iter=1000),
        )
        model.fit(X[train], y[train])
        pred[test] = model.predict_proba(X[test])[:, 1]
    if not np.isfinite(pred).all():
        raise RuntimeError("Could not produce predictions for every row")
    return float(roc_auc_score(y, pred))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate_auc(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
