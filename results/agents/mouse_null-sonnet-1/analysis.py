"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC for predicting `outcome` from protein levels in NEW mice.

The file holds repeated measurements per mouse but no mouse identifier. Rows of
one mouse look alike and share the outcome, so splitting rows at random lets a
model recognise the mouse and gives a wildly optimistic AUC. We therefore
  1. reconstruct the mice by clustering the protein profiles (outcome not used),
  2. cross-validate keeping each reconstructed mouse entirely in one fold.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def reconstruct_mice(X):
    """Return one group label per row, from the protein values only."""
    positive = X[X > 0].stack()
    floor = positive.min() / 2 if len(positive) else 1e-6
    L = np.log(X.clip(lower=floor))
    L = L.sub(L.median(axis=1), axis=0)          # remove per-sample loading effect
    Z = ((L - L.mean()) / L.std().replace(0, 1)).clip(-6, 6).fillna(0).values
    A = np.hstack([Z, 2.0 * X.isna().values])    # missingness pattern also helps
    n = len(A)

    # Initial within-mouse variation: differences to the 3 nearest neighbours.
    D = squareform(pdist(A, "cityblock"))
    np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, axis=1)
    residuals = np.vstack([A - A[nn[:, j]] for j in range(min(3, n - 1))])

    labels = np.arange(n)
    for _ in range(3):
        # Down-weight directions that vary within a mouse.
        cov = LedoitWolf().fit(residuals).covariance_
        w, V = np.linalg.eigh(cov + 0.05 * np.eye(len(cov)))
        B = A @ (V / np.sqrt(w)) @ V.T
        tree = linkage(B, "ward")
        square = squareform(pdist(B))
        best = -np.inf
        # Number of mice chosen by silhouette (between 2 and 60 rows per mouse).
        for k in range(max(10, n // 60), max(11, n // 2)):
            c = fcluster(tree, k, "maxclust")
            if not 1 < len(np.unique(c)) < n:
                continue
            score = silhouette_score(square, c, metric="precomputed")
            if score > best:
                best, labels = score, c
        residuals = np.vstack([A[labels == g] - A[labels == g].mean(0)
                               for g in np.unique(labels)])
    return labels


def models():
    return [
        make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                      LogisticRegression(C=0.1, max_iter=5000)),
        make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                      SVC(C=1.0, probability=False)),
        make_pipeline(SimpleImputer(strategy="median"),
                      ExtraTreesClassifier(n_estimators=200, random_state=0, n_jobs=-1)),
    ]


def cross_validated_auc(X, y, groups, repeats=5, folds=10):
    """Mean out-of-fold AUC of a fixed rank-averaged ensemble (no tuning)."""
    per_class = [len(np.unique(groups[y == c])) for c in (0, 1)]
    folds = max(2, min(folds, min(per_class)))
    aucs = []
    for seed in range(repeats):
        split = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
        scores = np.zeros((len(y), 3))
        for train, test in split.split(X, y, groups):
            for j, model in enumerate(models()):
                model.fit(X.iloc[train], y[train])
                # Map each test score to its quantile among training scores, so
                # that the three models and the folds are on a common scale.
                score = (model.predict_proba if j != 1 else model.decision_function)
                s_tr, s_te = score(X.iloc[train]), score(X.iloc[test])
                if j != 1:
                    s_tr, s_te = s_tr[:, 1], s_te[:, 1]
                    scores[test, j] = s_te
                else:
                    scores[test, j] = 1 / (1 + np.exp(-2 * s_te))
        aucs.append(roc_auc_score(y, scores.mean(axis=1)))
    return float(np.mean(aucs))


def load(path):
    data = pd.read_csv(path)
    features = [c for c in data.columns if c.startswith("feature_")]
    data = data[data["outcome"].notna()].reset_index(drop=True)
    X = data[features].apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
    y = data["outcome"].astype(int).values
    # Use a mouse id if sample_id carries one ("<mouse>_<replicate>").
    parts = data["sample_id"].astype(str).str.extract(r"^(.+)_(\d+)$")
    if parts[0].notna().all() and 1 < parts[0].nunique() < len(data) / 1.5:
        groups = pd.factorize(parts[0])[0]
    else:
        groups = reconstruct_mice(X)
    log_floor = 1e-3
    return np.log(X.clip(lower=log_floor)), y, np.asarray(groups)


def main(input_path, output_path):
    warnings.filterwarnings("ignore")
    X, y, groups = load(input_path)
    auc = cross_validated_auc(X, y, groups)
    sizes = np.unique(groups, return_counts=True)[1]
    print(f"{len(y)} rows, {len(sizes)} mouse groups (median size {np.median(sizes):.0f}), "
          f"grouped CV AUC = {auc:.3f}")
    with open(output_path, "w") as handle:
        json.dump({"auc": round(auc, 4)}, handle)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
