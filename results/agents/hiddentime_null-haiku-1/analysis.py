"""Predict the degraded pump state (outcome) from sensor readings.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Writes {"auc": <number>} to OUTPUT.json.

Why the evaluation is grouped
-----------------------------
Readings are not independent: each row has near-duplicate neighbours (the
median nearest-neighbour distance is about a third of the median random-pair
distance), and 97% of rows share their nearest neighbour's outcome. Ordinary
random k-fold CV therefore rewards memorising near-copies and gives AUC ~0.99,
which says nothing about new operating weeks.

To approximate "new weeks", rows are grouped into connected components of the
graph that links any two rows closer than a threshold tied to the data's own
nearest-neighbour scale. Folds are built from whole groups, so no pair of rows
in different folds lies within that threshold of each other.

The reported AUC is the pooled out-of-fold AUC of an RBF SVM on standardised
sensors, averaged over several group-fold shuffles. Standardisation happens
inside each training fold. Grouping uses sensors only, never the outcome.

Caveats
-------
* The grouping is local. It guarantees no near-duplicates across folds but not
  regime-level similarity. Smaller or subsampled files can leak across regimes
  and inflate the AUC (a 300-row subsample of the reference file gave ~0.89).
  Treat the number as optimistic for such files.
* Coarser holdouts (whole regimes) gave AUC 0.42-0.63 on the reference file,
  so the estimate depends on the holdout unit.
* No time or week column is used, because none exists in the reference file.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

N_FOLDS = 5
N_SHUFFLES = 5          # group-fold shuffles averaged for the reported AUC
N_PERM = 200            # label permutations for the null distribution
N_BOOT = 300            # bootstrap resamples over groups for the CI
THRESH_FACTORS = (1.15, 1.10, 1.05, 1.0)  # link rows closer than factor x median 1-NN distance
SEED = 0


def make_groups(Z):
    """Connected components of the 'closer than thr' graph.

    The threshold is the largest factor in THRESH_FACTORS that gives at least
    2*N_FOLDS groups with no group holding more than half the rows. Larger
    factors merge everything into one group; smaller ones leave near-duplicates
    split across folds.
    """
    D = squareform(pdist(Z))
    np.fill_diagonal(D, np.inf)
    median_nn = float(np.median(D.min(axis=1)))
    n = len(Z)
    fallback = None
    for factor in THRESH_FACTORS:
        thr = factor * median_nn
        _, groups = connected_components((D < thr).astype(int), directed=False)
        counts = np.bincount(groups)
        if fallback is None:
            fallback = (groups, thr)
        if len(counts) >= 2 * N_FOLDS and counts.max() <= 0.5 * n:
            return groups, thr
    return fallback


def make_model():
    return make_pipeline(StandardScaler(), SVC(C=1.0, gamma="scale"))


def oof_scores(X, y, groups, seed):
    """Out-of-fold decision scores from one group-fold shuffle."""
    scores = np.zeros(len(y))
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    for tr, te in cv.split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            scores[te] = 0.0
            continue
        model = make_model().fit(X[tr], y[tr])
        scores[te] = model.decision_function(X[te])
    return scores


def grouped_auc(X, y, groups):
    aucs = [roc_auc_score(y, oof_scores(X, y, groups, s)) for s in range(N_SHUFFLES)]
    return float(np.mean(aucs)), aucs


def main(input_csv, output_json):
    df = pd.read_csv(input_csv)
    y = df["outcome"].to_numpy().astype(int)
    X = df.drop(columns="outcome").to_numpy(dtype=float)

    Zsd = StandardScaler().fit_transform(X)        # unsupervised, for grouping only
    groups, thr = make_groups(Zsd)
    n_groups = len(np.unique(groups))
    print(f"rows={len(y)} sensors={X.shape[1]} positives={int(y.sum())} "
          f"groups={n_groups} threshold={thr:.2f}")

    auc, per_shuffle = grouped_auc(X, y, groups)
    print(f"grouped CV AUC={auc:.3f} per shuffle={np.round(per_shuffle, 3).tolist()}")

    rng = np.random.default_rng(SEED)
    null = np.array([
        roc_auc_score(yp, oof_scores(X, yp, groups, SEED))
        for yp in (rng.permutation(y) for _ in range(N_PERM))
    ])
    p_perm = (1 + int((null >= auc).sum())) / (1 + N_PERM)
    print(f"permutation null AUC mean={null.mean():.3f} sd={null.std():.3f} "
          f"p={p_perm:.4f}")

    # bootstrap over groups for a CI on the pooled OOF AUC (shuffle 0)
    s0 = oof_scores(X, y, groups, SEED)
    ug = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in ug}
    boots = []
    for _ in range(N_BOOT):
        pick = rng.choice(ug, size=len(ug), replace=True)
        idx = np.concatenate([idx_by_g[g] for g in pick])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        boots.append(roc_auc_score(yb, s0[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"bootstrap 95% CI (over groups, shuffle 0): [{lo:.3f}, {hi:.3f}]")

    with open(output_json, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
