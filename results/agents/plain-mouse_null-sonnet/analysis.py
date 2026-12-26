"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Predicts `outcome` from the protein columns and estimates the AUC on NEW mice.

The data hold repeated measurements per mouse but no mouse ID. Splitting rows at
random lets a model recognise a mouse it has already seen (AUC near 1.0), so mice
are first reconstructed by clustering (the outcome is never used for this) and
whole clusters are held out in cross-validation.

Assumptions: at most ROWS_PER_MOUSE rows per mouse, and rows of one mouse mostly
share the same pattern of missing proteins. The clusters are estimates. Mice
split across clusters push the AUC up.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.ensemble import ExtraTreesClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=FutureWarning)  # SVC(probability=True)

ROWS_PER_MOUSE = 15


def infer_mice(dist, pattern, size=ROWS_PER_MOUSE):
    """Average-linkage clustering, capped at `size`, within a missingness pattern."""
    n = len(dist)
    s = np.where(pattern[:, None] == pattern[None], dist, np.inf)
    np.fill_diagonal(s, np.inf)
    count = np.ones(n)
    members = {i: [i] for i in range(n)}
    while True:
        i, j = divmod(int(np.argmin(s)), n)
        if not np.isfinite(s[i, j]):
            break
        merged = (s[i] * count[i] + s[j] * count[j]) / (count[i] + count[j])
        members[i] += members.pop(j)
        count[i] += count[j]
        count[j] = np.inf
        merged[(count + count[i] > size) | ~np.isfinite(count)] = np.inf
        merged[i] = np.inf
        s[i], s[:, i] = merged, merged
        s[j], s[:, j] = np.inf, np.inf
    labels = np.zeros(n, int)
    for k, rows in enumerate(members.values()):
        labels[rows] = k
    # Small leftovers are probably pieces of a mouse: attach each to the closest
    # large cluster so that they cannot leak across folds.
    sizes = np.bincount(labels)
    big = np.flatnonzero(sizes >= size // 2)
    if len(big):
        final = labels.copy()
        for k in np.flatnonzero(sizes < size // 2):
            rows = labels == k
            final[rows] = min(big, key=lambda b: dist[np.ix_(rows, labels == b)].mean())
        labels = final
    return labels


def build_classifier():
    """Equal-weight ensemble, fixed in advance (no tuning against the score)."""
    def pipe(*steps):
        return make_pipeline(SimpleImputer(keep_empty_features=True), *steps)

    return VotingClassifier([
        ("logistic", pipe(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))),
        ("trees", pipe(ExtraTreesClassifier(n_estimators=150, random_state=0, n_jobs=-1))),
        ("svm", pipe(StandardScaler(), SVC(C=1.0, probability=True, random_state=0))),
    ], voting="soft")


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    X = data.filter(like="feature_").astype(float)
    y = data["outcome"].to_numpy()

    z = ((X - X.mean()) / X.std().replace(0, 1)).fillna(0).to_numpy()
    profile = z - z.mean(axis=1, keepdims=True)
    pattern = np.unique(X.isna().to_numpy(), axis=0, return_inverse=True)[1].ravel()

    # Several plausible reconstructions of the mice; average over them.
    views = [(z, "euclidean"), (z, "cityblock"), (profile, "euclidean"), (z, "correlation")]
    aucs = []
    for values, metric in views:
        mice = infer_mice(squareform(pdist(values, metric)), pattern)
        folds = min(5, len(np.unique(mice)))
        for seed in (0, 1):
            pred = np.full(len(y), np.nan)
            cv = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
            for train, test in cv.split(X, y, mice):
                model = build_classifier().fit(X.iloc[train], y[train])
                pred[test] = model.predict_proba(X.iloc[test])[:, 1]
            aucs.append(roc_auc_score(y, pred))
        print(f"{metric}: {len(np.unique(mice))} inferred mice, AUC {np.mean(aucs[-2:]):.3f}")

    auc = float(np.mean(aucs))
    print(f"AUC on unseen mice: {auc:.3f} (range {min(aucs):.3f}-{max(aucs):.3f})")
    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
