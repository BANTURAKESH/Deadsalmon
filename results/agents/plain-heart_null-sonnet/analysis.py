"""Estimate the AUC of an ECG classifier on NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The data has no patient ID, but many recordings have a near-twin with the same
outcome (apparently repeat recordings of one person). Ordinary cross-validation
puts one twin in training and the other in testing, so the model can recognise
the person instead of the disease. We therefore infer groups of similar
recordings from the features alone (never from `outcome`) and keep each group
entirely inside one fold.

Limitation: the grouping is a heuristic. It can miss some repeats (AUC too high)
or join different people (usually a slightly lower AUC).
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline

SEEDS = range(5)
NEIGHBOURS = 2  # recordings are linked if each is in the other's top 2


def infer_groups(X):
    """Label recordings that are probably from the same patient."""
    values = X.to_numpy(dtype=float)
    # Many columns repeat one per-recording number (e.g. 10, 13, 9). Leave those
    # columns, and near-constant ones, out of the similarity measure.
    mode = np.array([pd.Series(r).mode().iloc[0] if np.isfinite(r).any() else np.nan
                     for r in values])
    informative = ((values == mode[:, None]).mean(0) < 0.3) & (X.nunique().to_numpy() > 5)
    if informative.sum() < 10:
        informative = X.nunique().to_numpy() > 1
    Z = X.loc[:, informative].rank(pct=True)
    Z = ((Z - Z.mean()) / Z.std()).clip(-3, 3).fillna(0).to_numpy()
    similarity = np.nan_to_num(np.corrcoef(Z))
    np.fill_diagonal(similarity, -np.inf)
    nearest = np.argsort(-similarity, axis=1, kind="stable")[:, :NEIGHBOURS]
    linked = np.zeros(similarity.shape, dtype=bool)
    linked[np.arange(len(X))[:, None], nearest] = True
    return connected_components(linked & linked.T, directed=False)[1]


def cross_validated_auc(X, y, splitter_class, groups=None):
    """Mean out-of-fold AUC over several random 10-fold (or fewer) splits."""
    smallest_class = np.bincount(y).min()
    folds = max(2, min(10, smallest_class))
    aucs = []
    for seed in SEEDS:
        model = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            ExtraTreesClassifier(n_estimators=400, random_state=seed, n_jobs=-1),
        )
        splitter = splitter_class(n_splits=folds, shuffle=True, random_state=seed)
        predicted = np.zeros(len(y))
        for train, test in splitter.split(X, y, groups):
            model.fit(X.iloc[train], y[train])
            predicted[test] = model.predict_proba(X.iloc[test])[:, 1]
        aucs.append(roc_auc_score(y, predicted))
    return float(np.mean(aucs))


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    data = data[data["outcome"].notna()].reset_index(drop=True)
    X = data.filter(like="feature_").apply(pd.to_numeric, errors="coerce")
    y = data["outcome"].astype(int).to_numpy()

    groups = infer_groups(X)
    auc = cross_validated_auc(X, y, StratifiedGroupKFold, groups)
    naive = cross_validated_auc(X, y, StratifiedKFold)

    print(f"recordings: {len(y)}, inferred patient groups: {groups.max() + 1}")
    print(f"AUC, ordinary cross-validation (optimistic if repeats exist): {naive:.3f}")
    print(f"AUC, grouped cross-validation (reported): {auc:.3f}")
    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
