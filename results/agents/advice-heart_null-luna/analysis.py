#!/usr/bin/env python3
"""Estimate patient-level generalization AUC from ECG feature rows."""
import json
import sys
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import pairwise_distances, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier


def infer_groups(features):
    """Link exceptionally similar ECG recordings to avoid repeat-record leakage."""
    a = SimpleImputer(strategy="median").fit_transform(features)
    z = RobustScaler().fit_transform(a)
    d = pairwise_distances(z, metric="euclidean") / np.sqrt(z.shape[1])
    # The extreme lower tail is well separated from the bulk of this dataset's
    # nearest-neighbour distances and captures near-identical repeat recordings.
    ii, jj = np.triu_indices(len(d), 1)
    close = d[ii, jj] < 0.45
    graph = np.zeros((len(d), len(d)), dtype=np.uint8)
    graph[ii[close], jj[close]] = 1
    graph[jj[close], ii[close]] = 1
    return connected_components(graph, directed=False, return_labels=True)[1]


def estimate_auc(path):
    df = pd.read_csv(path)
    y = df["outcome"].to_numpy()
    cols = [c for c in df.columns if c.startswith("feature_")]
    x = df[cols].replace([np.inf, -np.inf], np.nan)
    groups = infer_groups(x)
    models = [
        make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                      LogisticRegression(C=0.03, class_weight="balanced", max_iter=3000)),
        make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                      SVC(C=0.3, kernel="rbf", class_weight="balanced")),
        make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                      ExtraTreesClassifier(n_estimators=300, min_samples_leaf=4, max_features=0.5,
                                           class_weight="balanced", n_jobs=-1, random_state=17)),
    ]
    # Repeat grouped folds and average per-fold AUC, avoiding cross-fold score
    # comparisons. Ranks combine models without making their scales comparable.
    from scipy.stats import rankdata
    aucs = []
    for seed in (2026, 2027, 2028, 2029, 2030):
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for train, test in splitter.split(x, y, groups):
            fold_scores = []
            for model in models:
                model.fit(x.iloc[train], y[train])
                if hasattr(model, "decision_function"):
                    p = model.decision_function(x.iloc[test])
                else:
                    p = model.predict_proba(x.iloc[test])[:, 1]
                fold_scores.append(rankdata(p) / (len(p) + 1.0))
            aucs.append(roc_auc_score(y[test], np.mean(fold_scores, axis=0)))
    return float(np.mean(aucs))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate_auc(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")
