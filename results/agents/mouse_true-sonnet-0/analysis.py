"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC (per measurement) for predicting `outcome` in mice not seen in training.

The file has repeated measurements per mouse and no mouse ID. A row-wise split puts the same
mouse in train and test, so a model can recognise the animal and score near 1.0. We therefore
reconstruct the mice from the protein profiles (never using `outcome`) and keep each
reconstructed mouse entirely inside one cross-validation fold.

Assumption: at most MAX_ROWS_PER_MOUSE measurements per mouse. If the data gains a real mouse
ID column, use it in place of infer_mice().
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

MAX_ROWS_PER_MOUSE = 15
N_REPEATS = 3


def capped_clusters(A, cap):
    """Ward clustering, skipping any merge that would exceed `cap` rows."""
    n = len(A)
    nodes = {i: [i] for i in range(n)}
    for t, (a, b, _, _) in enumerate(linkage(A, "ward")):
        a, b = int(a), int(b)
        if a in nodes and b in nodes and len(nodes[a]) + len(nodes[b]) <= cap:
            nodes[n + t] = nodes.pop(a) + nodes.pop(b)
    groups = np.empty(n, dtype=int)
    for g, rows in enumerate(nodes.values()):
        groups[rows] = g
    return groups


def infer_mice(X):
    """Group rows that come from the same animal. Uses features only."""
    L = np.log(X.where(X > 0))
    spread = (L.quantile(0.75) - L.quantile(0.25)).replace(0, 1)
    Z = ((L - L.median()) / spread).fillna(0).clip(-5, 5).to_numpy()
    Z = Z - Z.mean(axis=1, keepdims=True)  # remove overall loading differences
    A = np.hstack([Z, 2 * X.isna().to_numpy(float)])

    # Start with small, tight clusters; learn how replicates vary; re-cluster in that metric.
    groups = fcluster(linkage(A, "ward"), max(2, len(A) // 6), "maxclust")
    for _ in range(3):
        residual = A.copy()
        for g in np.unique(groups):
            residual[groups == g] -= A[groups == g].mean(axis=0)
        values, vectors = np.linalg.eigh(LedoitWolf().fit(residual).covariance_)
        whitener = vectors @ np.diag(np.clip(values, 1e-8, None) ** -0.5) @ vectors.T
        groups = capped_clusters(A @ whitener, MAX_ROWS_PER_MOUSE)
    return groups


def make_models():
    prep = lambda: (SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())
    return [
        make_pipeline(*prep(), LogisticRegression(C=0.03, max_iter=3000)),
        make_pipeline(*prep(), SVC(C=2)),
        make_pipeline(*prep(), ExtraTreesClassifier(300, n_jobs=4, random_state=0)),
    ]


def scores(model, X):
    """Probability-like score in (0, 1) so the three models can be averaged."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return 1 / (1 + np.exp(-2 * model.decision_function(X)))


def cross_validated_auc(X, y, groups):
    per_class = [len(np.unique(groups[y == c])) for c in (0, 1)]
    n_splits = max(2, min(10, *per_class))
    aucs = []
    for seed in range(N_REPEATS):
        oof = np.full(len(y), np.nan)
        cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
        for train, test in cv.split(X, y, groups):
            fitted = [m.fit(X.iloc[train], y[train]) for m in make_models()]
            oof[test] = np.mean([scores(m, X.iloc[test]) for m in fitted], axis=0)
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs))


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    y = data["outcome"].to_numpy()
    X = data.filter(regex=r"^feature_")
    groups = infer_mice(X)
    auc = cross_validated_auc(X, y, groups)

    sizes = np.bincount(groups)
    mixed = sum(len(np.unique(y[groups == g])) > 1 for g in np.unique(groups))
    print(f"rows={len(y)} inferred_mice={len(sizes)} median_rows={np.median(sizes):.0f} "
          f"mixed_outcome_groups={mixed} grouped_cv_auc={auc:.3f}")
    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
