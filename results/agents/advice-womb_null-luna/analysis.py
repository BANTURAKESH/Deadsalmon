#!/usr/bin/env python3
"""Estimate patient-level gene-expression AUC from a cell-level table."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main(inp, out):
    df = pd.read_csv(inp)
    if "outcome" not in df:
        raise ValueError("input must contain outcome")
    y = df["outcome"].to_numpy(dtype=int)
    genes = [c for c in df.columns if c.startswith("gene_")]
    if not genes:
        raise ValueError("no gene_ columns found")
    X = df[genes].to_numpy(dtype=float)

    # sample_id is a cell identifier. Infer patient-like groups from
    # outcome-blind multigene similarity so related cells stay in one fold.
    Xp = SimpleImputer(strategy="median").fit_transform(X)
    Xp = np.log1p(np.maximum(Xp, 0))
    n = len(y)
    n_groups = max(2, min(int(round(n / 4)), n - 1))
    n_pc = max(1, min(30, Xp.shape[1], n - 1))
    Z = PCA(n_components=n_pc, random_state=7).fit_transform(Xp)
    groups = AgglomerativeClustering(n_clusters=n_groups, linkage="ward").fit_predict(Z)

    # Out-of-fold predictions keep each inferred group wholly in train or test.
    cv = GroupKFold(n_splits=min(5, len(np.unique(groups))))
    pred = np.full(n, np.nan)
    for train, test in cv.split(X, y, groups):
        k = min(30, X.shape[1], max(1, len(train) // 5))
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            SelectKBest(f_classif, k=k),
            StandardScaler(),
            LogisticRegression(C=0.1, max_iter=2000),
        )
        model.fit(X[train], y[train])
        pred[test] = model.predict_proba(X[test])[:, 1]
    auc = float(roc_auc_score(y, pred))
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
