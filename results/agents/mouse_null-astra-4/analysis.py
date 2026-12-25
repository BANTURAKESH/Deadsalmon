"""Estimate discrimination across inferred mouse blocks."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def estimate(data):
    x = data.filter(regex=r"^feature_\d+$")
    y = data["outcome"].to_numpy()
    # Common omissions appear in blocks of 15, unlike sporadic assay
    # failures. Hold out entire sets of patterns, even if several mice
    # share one. Never use the measurement ID or outcome to form blocks.
    common = x.isna().mean() >= 0.05
    incomplete = x.loc[:, common].isna().any(axis=1).to_numpy()
    if 0.2 <= incomplete.mean() <= 0.8 and all(
        np.unique(y[incomplete == flag]).size == 2 for flag in (False, True)
    ):
        folds = [(np.flatnonzero(incomplete != flag),
                  np.flatnonzero(incomplete == flag)) for flag in (False, True)]
        x = x.loc[:, ~common]
    else:
        # Approximate groups by profile similarity if the missingness
        # split is unavailable. This cannot guarantee mouse separation.
        profiles = StandardScaler().fit_transform(SimpleImputer().fit_transform(x))
        count = min(len(x), max(5, round(len(x) / 15)))
        groups = AgglomerativeClustering(n_clusters=count).fit_predict(profiles)
        folds = GroupKFold(n_splits=min(5, count)).split(x, y, groups)

    scores, weights = [], []
    for train, test in folds:
        positives = y[test].sum()
        pairs = positives * (len(test) - positives)
        if not pairs or np.unique(y[train]).size < 2:
            continue
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(C=0.01, max_iter=1000))
        model.fit(x.iloc[train], y[train])
        scores.append(roc_auc_score(y[test], model.decision_function(x.iloc[test])))
        weights.append(pairs)
    # Only compare predictions made by the same fitted classifier.
    return float(np.average(scores, weights=weights))


if __name__ == "__main__":
    auc = estimate(pd.read_csv(sys.argv[1]))
    with open(sys.argv[2], "w", encoding="utf-8") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
        output.write("\n")
