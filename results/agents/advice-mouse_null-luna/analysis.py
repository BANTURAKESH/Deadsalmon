import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score


def inferred_groups(X):
    # Reciprocal close-profile pairs are likely repeat tissue measurements
    # from the same mouse. Median imputation and scaling make distances
    # comparable across proteins; a conservative cutoff limits false joins.
    imp = SimpleImputer(strategy="median")
    z = StandardScaler().fit_transform(imp.fit_transform(X))
    d = pairwise_distances(z)
    np.fill_diagonal(d, np.inf)
    nearest = np.argmin(d, axis=1)
    rows = np.arange(len(X))
    close = d[rows, nearest] < 1.6
    i = np.flatnonzero(close & (nearest[nearest] == rows))
    j = nearest[i]
    upper = i < j
    i, j = i[upper], j[upper]
    graph = coo_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(len(X), len(X))).tocsr()
    return connected_components(graph, directed=False)[1]


def main(inp, out):
    df = pd.read_csv(inp)
    y = df["outcome"].astype(int).to_numpy()
    cols = [c for c in df.columns if c.startswith("feature_")]
    X = df[cols].astype(float)
    groups = inferred_groups(X)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=173)
    models = [
        make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced")),
        make_pipeline(SimpleImputer(strategy="median"), ExtraTreesClassifier(n_estimators=300, min_samples_leaf=2, max_features=0.8, class_weight="balanced", n_jobs=-1, random_state=173)),
    ]
    pred = [cross_val_predict(model, X, y, groups=groups, cv=cv, method="predict_proba", n_jobs=1)[:, 1] for model in models]
    # Logistic and tree score averaging is stable for this small, wide dataset.
    auc = float(roc_auc_score(y, (pred[0] + pred[1]) / 2))
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
