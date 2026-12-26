#!/usr/bin/env python3
"""Estimate protein-profile AUC on unseen mice using grouped nested CV."""

import json
import sys

import numpy as np
import pandas as pd
from deadsalmon import find_groups
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def group_auc(y, pred, groups):
    frame = pd.DataFrame({"y": y, "pred": pred, "group": groups})
    # Each mouse contributes one outcome and one average prediction.
    grouped = frame.groupby("group", sort=False).agg(y=("y", "mean"), pred=("pred", "mean"))
    return roc_auc_score(grouped.y >= 0.5, grouped.pred)


def model(c):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=2000, solver="lbfgs"),
    )


def estimate_auc(path):
    data = pd.read_csv(path)
    y = data["outcome"].to_numpy(dtype=int)
    columns = [c for c in data.columns if c.startswith("feature_")]
    X = data[columns]
    # sample_id identifies measurements, not mice; infer repeated-mouse groups
    # from the protein measurements and keep those groups within each fold.
    groups = np.asarray(find_groups(X).groups)

    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2026)
    oof = np.full(len(y), np.nan)
    candidates = (0.01, 0.1, 1.0, 10.0)
    for train, test in outer.split(X, y, groups):
        inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=31415)
        inner_splits = list(inner.split(X.iloc[train], y[train], groups[train]))
        scores = []
        for c in candidates:
            pred = np.full(len(train), np.nan)
            for itrain, ival in inner_splits:
                fit = model(c)
                fit.fit(X.iloc[train[itrain]], y[train[itrain]])
                pred[ival] = fit.predict_proba(X.iloc[train[ival]])[:, 1]
            scores.append(group_auc(y[train], pred, groups[train]))
        best_c = candidates[int(np.argmax(scores))]
        fit = model(best_c)
        fit.fit(X.iloc[train], y[train])
        oof[test] = fit.predict_proba(X.iloc[test])[:, 1]
    return float(group_auc(y, oof, groups))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate_auc(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as out:
        json.dump({"auc": auc}, out)
        out.write("\n")
